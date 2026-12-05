# Machine Learning: companion files

Companion code and datasets for the book **Machine Learning: A Practical Introduction with Python and PyCaret**.

**Author:** Laman Rahimova

> **Licence:** the code, apps, scripts and synthetic datasets in this repository are released under the [MIT License](LICENSE). The text and figures of the book itself are not part of this repository and remain © 2026 Laman Rahimova, all rights reserved.

## Contents

| Folder | What it holds |
|---|---|
| `data/` | The datasets used in the book. **All datasets are synthetic**: they were generated for this book and describe no real person, customer or company. |
| `scripts/` | The scripts that generated each dataset. Run them to recreate the data exactly. |
| `code/` | The code of each chapter, split into `# %%` cells. Run the cells one by one in VS Code or JupyterLab, or run the whole file. |
| `models/` | Saved models are written here when you run the chapter code. They are not stored in the repository. |
| `apps/` | The Streamlit apps of Chapter 11, with their own `requirements.txt` and copies of the two models they use. |

| Chapter | Code | Dataset |
|---|---|---|
| 3 About the Book | `code/ch03_check_setup.py` | — |
| 4 Introduction to ML | `code/ch04_intro.py`, `code/ch04_exercises.py` | generated in the code |
| 5 Regression | `code/ch05_regression.py`, `code/ch05_exercises.py` | `data/insurance_charges.csv` |
| 6 Classification | `code/ch06_classification.py`, `code/ch06_exercises.py` | `data/loan_default.csv` |
| 7 Clustering | `code/ch07_clustering.py`, `code/ch07_exercises.py` | `data/retail_customers.csv` |
| 8 Anomaly Detection | `code/ch08_anomaly.py`, `code/ch08_exercises.py` | `data/supplier_invoices.csv` |
| 9 Natural Language Processing | `code/ch09_nlp.py`, `code/ch09_exercises.py` | `data/bank_complaints.csv` |
| 10 Time Series Forecasting | `code/ch10_time_series.py`, `code/ch10_exercises.py` | `data/electricity_demand.csv` |
| 11 Deployment | `apps/insurance_app.py`, `apps/loan_app.py`, `apps/solutions/` | models from Chapters 5 and 6 (copies in `apps/models/`) |

## Setup (Windows, macOS or Linux)

PyCaret 3.3.2 runs only on **Python 3.9, 3.10 or 3.11**. The book uses Python 3.11. Chapter 3 of the book explains every step in detail.

**Option A (recommended): uv.** uv can download Python 3.11 for you.

```powershell
# Windows PowerShell: install uv (official command from docs.astral.sh/uv), then reopen PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# in the repository folder
uv venv --python 3.11
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
uv pip install -r requirements.txt
python code/ch03_check_setup.py
```

**Option B: python.org installer.** Python 3.11.9 is the last 3.11 release with a Windows installer.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Known issue:** a clean install of PyCaret 3.3.2 fails on `import pycaret.regression` with `ModuleNotFoundError: No module named 'six'`. `requirements.txt` already includes `six` to fix this.

**Known issue:** statsmodels 0.15 (August 2026) breaks the ETS forecasting model in PyCaret 3.3.2 (`ETSResults.simulate() got an unexpected keyword argument 'random_state'`). `requirements.txt` pins `statsmodels<0.15`.

**Known issue:** in PyCaret 3.3.2, `predict_model()` fails for k-means on new data (`Buffer dtype mismatch`). Chapter 7 shows a workaround.

**Known issue (Chapter 11):** pyarrow 26 needs NumPy 2, but PyCaret 3.3.2 needs NumPy 1.26. Streamlit tables then fail with `ImportError: pyarrow requires NumPy 2.0 or newer`. `apps/requirements.txt` pins `pyarrow<26`.

## Running the Chapter 11 apps

```powershell
uv pip install -r apps\requirements.txt
streamlit run apps\insurance_app.py
streamlit run apps\loan_app.py
```

To deploy on Streamlit Community Cloud, select **Python 3.11** under *Advanced settings* (PyCaret 3.3.2 does not support newer versions) and use `apps/insurance_app.py` or `apps/loan_app.py` as the file path. Chapter 11 explains every step.

Always run the code from the repository's top folder, so that paths such as `data/insurance_charges.csv` work.

## Tested environment

Python 3.11, PyCaret 3.3.2, scikit-learn 1.4.2, pandas 2.1.4, NumPy 1.26.4, Matplotlib 3.7.5, LightGBM 4.7.0, statsmodels 0.14.6, Streamlit 1.68.0 (Linux, 5 December 2026).
