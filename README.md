# Machine Learning: companion files

Companion code and datasets for the book **Machine Learning: A Practical Introduction with Python and PyCaret**.

**Author:** Laman Rahimova

> Status: work in progress. Chapters are added as the book is written. Licence: not yet chosen. Until a licence is added, all rights are reserved.

## Contents

| Folder | What it holds |
|---|---|
| `data/` | The datasets used in the book. **All datasets are synthetic**: they were generated for this book and describe no real person, customer or company. |
| `scripts/` | The scripts that generated each dataset. Run them to recreate the data exactly. |
| `code/` | The code of each chapter, split into `# %%` cells. Run the cells one by one in VS Code or JupyterLab, or run the whole file. |
| `models/` | Saved models are written here when you run the chapter code. They are not stored in the repository. |

| Chapter | Code | Dataset |
|---|---|---|
| 5 Regression | `code/ch05_regression.py`, `code/ch05_exercises.py` | `data/insurance_charges.csv` |
| 6 Classification | coming soon | `data/loan_default.csv` |
| 7 Clustering | coming soon | `data/retail_customers.csv` |
| 8 Anomaly Detection | coming soon | `data/supplier_invoices.csv` |
| 9 Natural Language Processing | coming soon | `data/bank_complaints.csv` |
| 10 Time Series Forecasting | coming soon | `data/electricity_demand.csv` |
| 11 Deployment | coming soon | models from Chapters 5 and 6 |

## Setup (Windows, macOS or Linux)

PyCaret 3.3.2 runs only on **Python 3.9, 3.10 or 3.11**. The book uses Python 3.11.

```bash
# 1. Create and activate a virtual environment with Python 3.11
py -3.11 -m venv .venv           # Windows
.venv\Scripts\activate           # Windows
# python3.11 -m venv .venv && source .venv/bin/activate   # macOS / Linux

# 2. Install the packages
pip install -r requirements.txt

# 3. Run a chapter from the repository folder
python code/ch05_regression.py
```

**Known issue:** a clean install of PyCaret 3.3.2 fails on `import pycaret.regression` with `ModuleNotFoundError: No module named 'six'`. `requirements.txt` already includes `six` to fix this.

Always run the code from the repository's top folder, so that paths such as `data/insurance_charges.csv` work.

## Tested environment

Python 3.11, PyCaret 3.3.2, scikit-learn 1.4.2, pandas 2.1.4, NumPy 1.26.4, Matplotlib 3.7.5, LightGBM 4.7.0 (Linux, 5 December 2026).
