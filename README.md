# TransactIQ — Customer Transaction Prediction
## 🚀 Live Application

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://transactiq-customer-prediction.streamlit.app/)

[Launch TransactIQ](https://transactiq-customer-prediction.streamlit.app/)

**PRCP-1003 · Data Science Capstone | Vijayaraja S**

A binary classification project to predict whether a customer will make a specific transaction, using 200 anonymized numerical features. Includes an executed notebook, fitted Gaussian Naive Bayes parameters, a Streamlit dashboard and an optional standalone web demo.

## Model results

| Metric | Held-out test |
|---|---:|
| Accuracy | 90.60% |
| ROC-AUC | 0.8881 |
| Average precision | 0.5755 |
| Precision | 53.04% |
| Recall | 56.04% |
| F1 | 0.5450 |

The highest-scored 10% of test customers contained 54.43% of actual positives (5.44× lift). Gaussian Naive Bayes outperformed six other tested configurations on validation average precision. Test metrics use a validation-selected F1 threshold of 0.268326.

## Project files

- `PRCP-1003-CustTransPred.ipynb` — executed analysis, charts, training, evaluation, model comparison and conclusion.
- `app.py` — Streamlit dashboard, single and batch prediction.
- `predictor.py` and `model.json` — portable fitted model inference; no training file is required to run the dashboard.
- `requirements.txt` — runtime dependencies.
- `requirements-training.txt` — notebook environment for reproducibility.
- `web_demo/` — standalone HTML/CSS/JavaScript version. Serve via a local HTTP server (not by opening the local HTML file directly).

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux; Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository, then upload the contents of this project folder.
2. Sign in to https://share.streamlit.io and choose Create app.
3. Select your repository, branch `main`, and file `app.py`.
4. Choose Python 3.12 if available and deploy.
5. Add the resulting Streamlit URL to this README and your GitHub repository's About section.

## Reproduce the analysis

Use the institute-provided `PRCP-1003-CustTransPred.zip` locally (dataset is excluded from this repository). Install `requirements-training.txt`, put the ZIP beside the notebook, and run the notebook. The training data has 200,000 rows and 200 anonymous predictors. It uses disjoint stratified training, validation and test partitions. The full project report is included in the notebook.

## Model demonstration

The included model parameters were fitted on the original training split and are not a heuristic. Demo inputs are synthetic, not historical customer records; inference uses a portable Gaussian likelihood computation, which may differ slightly from scikit-learn in floating-point rounding. No raw training dataset is shared. Streamlit CSV files are processed by its server; use anonymized test data only. The standalone browser demo processes CSV locally.

This is an educational model, not a production banking or credit decision system. No independently labeled future cohort was supplied. External validation, calibration, fairness assessment and operational review are needed before deployment. Review your institute's data and publication permissions before making this repository public.
