# Forecasting Electricity Demand Under Severe Load Shedding

Code, trained models and predictions for an explainable and statistically validated benchmark of one-hour-ahead electricity demand forecasting on the Bangladesh national grid (PGCB), April 2015 to March 2026.

Load shedding occurred in fewer than 1% of hours before 2022 and in 44% of hours from 2022 to 2025. Eleven models are compared under one leak-free protocol and scored on the same 14,142 test hours (1 July 2024 to 8 March 2026), 41% of which had load shedding.

## Main results

Test RMSE in MW. Deep learning rows show the mean ± standard deviation over seeds.

| Model | RMSE | MAPE (%) | RMSE, shedding hours | RMSE, normal hours |
|---|---|---|---|---|
| PatchTST (BatchNorm) | 203.8 ± 3.5 | 1.26 | 196.9 | 208.6 |
| iTransformer (BatchNorm) | 217.1 ± 5.6 | 1.36 | 215.7 | 217.9 |
| CNN-BiLSTM (LayerNorm) | 223.6 ± 2.2 | 1.44 | 216.9 | 228.2 |
| BiGRU (LayerNorm) | 231.5 ± 4.3 | 1.46 | 238.3 | 226.5 |
| XGBoost | 308.1 | 1.89 | 360.9 | 264.7 |
| Random Forest | 318.6 | 2.00 | 326.5 | 312.9 |
| ElasticNet / Bayesian Ridge | 368.3 | 2.36 | 371.1 | 366.4 |
| Persistence (t-1) | 483.9 | 3.28 | 489.4 | 480.1 |

PatchTST is significantly more accurate than every other model (Diebold-Mariano with Newey-West variance and Holm correction, p < 0.001). The error of XGBoost rises by 36% in shedding hours, while the deep learning models keep their accuracy.

## Repository layout

```
src/                 configuration, metrics, deep learning models, plot style
notebooks/           01 to 07, run in order
data/raw/            PGCB data (download, see below)
data/external/       hourly weather, three-city average (Open-Meteo)
data/processed/      written by notebook 01
models/              trained classical and deep learning models
results/             metrics, hourly test predictions, tuned settings, XAI and test outputs
tables/              CSV tables behind the manuscript tables
figures/             written by the notebooks
```

| Notebook | Content |
|---|---|
| `01_data_preparation` | cleaning, hourly grid, 30 causal features, chronological split |
| `02_eda_load_shedding` | dataset overview and load-shedding regime (Figs. 1 and 2) |
| `03_classical_models` | naive, linear, Random Forest and XGBoost baselines |
| `04_deep_learning` | PatchTST, iTransformer, CNN-BiLSTM and BiGRU, LayerNorm and BatchNorm variants |
| `05_xai` | TreeSHAP, Integrated Gradients and occlusion |
| `06_statistical_tests` | Diebold-Mariano, Wilcoxon and block bootstrap tests |
| `07_paper_figures` | manuscript figures in `figures/paper/` |

## Data

The PGCB records are published separately on Mendeley Data: [doi:10.17632/vpk8spw2mm.1](https://doi.org/10.17632/vpk8spw2mm.1). Download `pgcb_V1_raw.csv` into `data/raw/`.

Weather data come from the [Open-Meteo](https://open-meteo.com/) historical archive (CC BY 4.0) and are included in `data/external/`.

## Setup

Python 3.11 is required.

```
pip install -r requirements.txt
```

Run the notebooks from the `notebooks/` folder in order. All paths are set in `src/config.py`.

## Reproducing the results

- Notebook 01 must be run first. It writes `data/processed/prep.pkl`, which the later notebooks load.
- Notebook 03 reuses the tuned settings in `results/params/`. The Random Forest model file (about 280 MB) is not included, so the notebook refits it from these settings.
- Notebook 04 loads the trained weights in `models/dl/` and does not retrain. The deep learning models were trained on a Google Colab T4 GPU. Full retraining takes about 1.5 h on a T4.
- Notebooks 05 to 07 use only saved models and predictions.

Hours whose demand value was missing or interpolated are never used for training or scoring.

## Citation

If you use this code, please cite the repository (see `CITATION.cff`) and the dataset:

Shekh, M. I., and Rafi, R. H. Hourly Electricity Generation, Demand, Load Shedding, and Fuel Mix Dataset for Bangladesh (2015-2026). Mendeley Data. https://doi.org/10.17632/vpk8spw2mm.1

## License

The code is released under the MIT License. The PGCB dataset is distributed under the licence stated on its Mendeley Data page.
