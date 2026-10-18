"""Deep learning models, window batching and training loop (used by notebooks 04 and 05)."""

import time

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm


# Windows and batching

def window_index(idx, lookback):
    """Row positions for each window: rows t-lookback+1 ... t (every row is causal for its own target)."""
    return idx[:, None] + np.arange(-lookback + 1, 1)


def batches(X, y, idx, lookback, batch_size, shuffle=False, rng=None):
    order = rng.permutation(len(idx)) if shuffle else np.arange(len(idx))
    for start in range(0, len(idx), batch_size):
        b = idx[order[start:start + batch_size]]
        if shuffle and len(b) < 2:
            continue
        xb = X[torch.as_tensor(window_index(b, lookback))]
        yield xb, (y[torch.as_tensor(b)] if y is not None else None)


@torch.no_grad()
def predict(model, X, idx, lookback, device, batch_size=1024):
    model.eval()
    out = [model(xb.to(device)).cpu() for xb, _ in batches(X, None, idx, lookback, batch_size)]
    return torch.cat(out).numpy()


# Building blocks

def norm(d, use_bn):
    return BatchNormTokens(d) if use_bn else nn.LayerNorm(d)


class BatchNormTokens(nn.Module):
    """BatchNorm1d over the feature axis of (batch, tokens, d)."""

    def __init__(self, d):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)

    def forward(self, x):
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, use_bn):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model))
        self.n1, self.n2 = norm(d_model, use_bn), norm(d_model, use_bn)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.n1(x + self.drop(self.attn(x, x, x, need_weights=False)[0]))
        return self.n2(x + self.drop(self.ff(x)))


def head_norm(d, use_bn):
    return nn.BatchNorm1d(d) if use_bn else nn.Identity()


# Models. Input (batch, lookback, n_features), output (batch,) scaled demand at t.

class ITransformer(nn.Module):
    """Each variable's whole window is one token; attention runs across variables."""

    def __init__(self, n_features, lookback, use_bn, d_model=32, n_heads=4, d_ff=64,
                 n_layers=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(lookback, d_model)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout, use_bn)
                                     for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(n_features * d_model, 1))

    def forward(self, x):
        z = self.embed(x.transpose(1, 2))
        for layer in self.layers:
            z = layer(z)
        return self.head(z).squeeze(-1)


class PatchTST(nn.Module):
    """Channel-independent patches of each variable, shared encoder, flatten head."""

    def __init__(self, n_features, lookback, use_bn, patch_len=24, stride=24, d_model=32,
                 n_heads=4, d_ff=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        n_patches = (lookback - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, d_model))
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout, use_bn)
                                     for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(n_features * n_patches * d_model, 1))

    def forward(self, x):
        b, _, c = x.shape
        p = x.transpose(1, 2).unfold(-1, self.patch_len, self.stride)
        z = self.embed(p.reshape(b * c, -1, self.patch_len)) + self.pos
        for layer in self.layers:
            z = layer(z)
        return self.head(z.reshape(b, -1)).squeeze(-1)


class CNNBiLSTM(nn.Module):
    def __init__(self, n_features, lookback, use_bn, channels=64, hidden=64, dropout=0.1):
        super().__init__()
        bn = (lambda c: nn.BatchNorm1d(c)) if use_bn else (lambda c: nn.Identity())
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, 3, padding=1), bn(channels), nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1), bn(channels), nn.ReLU())
        self.lstm = nn.LSTM(channels, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(head_norm(2 * hidden, use_bn), nn.Dropout(dropout),
                                  nn.Linear(2 * hidden, 1))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.head(self.lstm(h)[0][:, -1]).squeeze(-1)


class BiGRU(nn.Module):
    def __init__(self, n_features, lookback, use_bn, hidden=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, n_layers, batch_first=True, bidirectional=True,
                          dropout=dropout)
        self.head = nn.Sequential(head_norm(2 * hidden, use_bn), nn.Dropout(dropout),
                                  nn.Linear(2 * hidden, 1))

    def forward(self, x):
        return self.head(self.gru(x)[0][:, -1]).squeeze(-1)


MODELS = {"iTransformer": ITransformer, "PatchTST": PatchTST, "CNN-BiLSTM": CNNBiLSTM, "BiGRU": BiGRU}


def build_model(name, n_features, lookback, use_bn):
    return MODELS[name](n_features, lookback, use_bn)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Training

def train_model(model, X, y, idx_tr, idx_va, lookback, device, cfg, seed, cap_min, desc=""):
    """AdamW + Huber, ReduceLROnPlateau, early stopping on validation loss, wall-clock cap."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=cfg["lr_patience"])
    loss_fn = nn.HuberLoss(delta=cfg["huber_delta"])
    y_va = y[torch.as_tensor(idx_va)]

    best, best_state, wait, hist = np.inf, None, 0, []
    t0, stop = time.time(), "max_epochs"
    bar = tqdm(range(1, cfg["max_epochs"] + 1), desc=desc, unit="ep")
    for epoch in bar:
        model.train()
        tr_loss, n = 0.0, 0
        for xb, yb in batches(X, y, idx_tr, lookback, cfg["batch_size"], shuffle=True, rng=rng):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            tr_loss += loss.item() * len(yb)
            n += len(yb)
        va_loss = loss_fn(torch.as_tensor(predict(model, X, idx_va, lookback, device)), y_va).item()
        sched.step(va_loss)
        hist.append({"epoch": epoch, "train_loss": tr_loss / n, "val_loss": va_loss,
                     "lr": opt.param_groups[0]["lr"], "minutes": (time.time() - t0) / 60})
        if va_loss < best - 1e-5:
            best, wait = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        bar.set_postfix(train=f"{tr_loss / n:.4f}", val=f"{va_loss:.4f}", best=f"{best:.4f}")
        if wait >= cfg["patience"]:
            stop = "early_stopping"
            break
        if time.time() - t0 > cap_min * 60:
            stop = "time_cap"
            break
    bar.close()
    model.load_state_dict(best_state)
    return {"best_val_loss": best, "epochs": len(hist), "stop": stop,
            "minutes": (time.time() - t0) / 60, "history": hist}
