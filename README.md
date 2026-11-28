# EU Bank Defaulted Exposure: Macro Drivers and ML Satellite Models

QM 640 Data Analytics Capstone, Walsh College (Fall 2026). Author: Amit Gupta.

This repository builds a public panel of EU banks' IRB credit exposures from the European Banking
Authority (EBA) EU-wide Transparency Exercises 2021–2025 and joins it with Eurostat and ECB macro data.
It is used to test (1) how the defaulted exposure ratio responds to unemployment, (2) whether that
response differs by exposure class, (3) whether a gradient-boosted model forecasts changes better than
a linear satellite model, and (4) whether it gives a better early warning of material increases.

## What is in the panel

One row = bank × counterparty country × IRB exposure class × quarter (Sep 2020 – Jun 2025).

| Item | Value |
|---|---|
| Banks | 74 |
| EU/EEA counterparty countries | 27 |
| Quarterly reference dates | 20 |
| Cell-quarters | 16,924 |
| Complete cases, RQ1–RQ2 | 14,209 |
| Complete cases, RQ3–RQ4 | 13,116 (test: 2,885) |

See `reports/coverage.csv`, `reports/descriptives.csv` and `data/processed/data_dictionary.csv`.

## Repository layout

```
├── README.md
├── DATASHEET.md                 dataset datasheet (Gebru et al., 2021)
├── requirements.txt / environment.yml
├── data/
│   ├── raw/                     Eurostat + ECB series (small, committed); EBA raw files are downloaded here (not committed)
│   ├── interim/                 compact EBA extracts: eba_irb_cells.csv, eba_bank_items.csv, eba_country_codes.csv
│   └── processed/               panel_eu_irb.csv (analysis panel), data_dictionary.csv
├── src/
│   ├── config.py                URLs, item codes, filters, seed
│   ├── 01_extract.py            download EBA 2021–2025, Eurostat, ECB; write data/interim
│   ├── 02_build_panel.py        build data/processed/panel_eu_irb.csv
│   ├── 03_eda_summary.py        coverage table, descriptives
│   ├── 04_clean_eda.py          cleaning log, missing values, outliers, EDA figures
│   ├── 00_build_db.py           load all data into SQLite (data/capstone.db) with analysis views
│   ├── db.py                    read-only data-access layer used by every analysis script
│   ├── 05_models.py             RQ1–RQ4 models, Diebold–Mariano and DeLong tests, SHAP
│   ├── 06_final_analysis.py     challengers (Huber XGBoost, random forest, MLP), train/test metrics,
│   │                            calibration, rolling origin, robustness; saves the production model
│   ├── 07_score_quarter.py      deployment: quarterly batch scoring -> CSV + reports/dashboard.html
│   ├── 08_architecture.py       architecture diagram
│   └── sample_size.py           sample size calculation (final N = 9,278)
└── reports/                     result tables (.csv, .json) and figures/
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd src
python 01_extract.py      # optional: re-downloads ~600 MB of EBA files and rebuilds data/interim
python 02_build_panel.py  # builds the analysis panel from data/interim + data/raw
python 00_build_db.py     # loads everything into data/capstone.db (tables + views)
python 03_eda_summary.py  # coverage, descriptives
python 04_clean_eda.py    # cleaning log, missing values, outliers, EDA figures
python 05_models.py       # RQ1–RQ4 core models and tests (seed 42)
python 06_final_analysis.py  # final challengers, robustness, production model (models/)
python 07_score_quarter.py   # score the newest quarter -> reports/early_warning_<date>.csv, dashboard.html
python 08_architecture.py    # architecture figure
python sample_size.py     # sample size table (final N = 9,278)
```

Steps 02–05 and the sample size script run in about two minutes from the committed files.
Step 01 is only needed to rebuild from the original sources.

## Key definitions

- **DER** = defaulted original exposure ÷ total original exposure × 100 (IRB, per class and country).
- **d_der** = quarter-on-quarter change in DER (percentage points). Dependent variable for RQ1–RQ3.
- **rise_next** = 1 if next quarter's d_der > 0.10 pp. Dependent variable for RQ4.
- Macro and bank variables are lagged one quarter. Cells with original exposure below EUR 1 million are removed (EUR 10 million is used as a robustness check).

## Data sources and reuse

- EBA EU-wide Transparency Exercise (2021–2025): https://www.eba.europa.eu/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise
- Eurostat database (une_rt_q, namq_10_gdp, prc_hpi_q, prc_hicp_manr, irt_lt_mcby_q): https://ec.europa.eu/eurostat/data/database
- ECB MFI interest rate statistics (MIR): https://data.ecb.europa.eu/

All three publishers allow reuse with acknowledgement of the source. No personal data are included.
Code is released under the MIT licence.
