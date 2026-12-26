# Customer Churn & Retention Analytics Dashboard

An interactive Streamlit dashboard for exploring customer churn, evaluating a Random Forest classifier, and translating observed patterns into retention actions.

## Run locally

1. Create and activate a Python virtual environment (recommended).
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the dashboard from this folder:

   ```bash
   streamlit run app.py
   ```

The dashboard loads `data/European_Bank.csv` by default. You can also upload a CSV or TSV file from the sidebar. The uploaded dataset must contain the columns listed in `app.py`.

## Model evaluation

The dashboard reproduces the notebook workflow: stratified fit/validation/test split, preprocessing fitted on fit data, threshold selection using validation F1-score, and one final evaluation on the held-out test set. The test set is not used to select the threshold.

Verified reference results for the finalized dataset:

- Threshold: 0.575
- Accuracy: 83.45%
- Precision: 59.00%
- Recall: 61.18%
- F1-score: 60.07%
- ROC-AUC: 84.99%
- PR-AUC: 65.84%
- Confusion matrix (TN, FP, FN, TP): 1,420, 173, 158, 249

The dashboard trains the model when it starts; these reference values are a reproducibility check, not hard-coded dashboard metrics. If the dataset or training workflow changes, results may change.

## Business insights

The Business Insights section recalculates segment churn rates using the current sidebar filters. It reports the highest observed churn group for activity, geography, age and product count (when a group has at least 30 customers), then provides suggested actions. Held-out test-set model metrics and confusion-matrix interpretation remain separate from filtered descriptive insights.

All recommendations are hypotheses for testing. Observational churn patterns do not establish causation.
