UCI = "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data"
CFPB = "https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/"
NOTES = {
    "UCI · Cost matrix": "The German Credit benchmark assigns five cost units to a missed bad credit and one to a good credit misclassified as bad. This demo estimates a score and does not apply a decision rule.",
    "CFPB · Historical example (2022)": "In its 2022 circular 03, the US CFPB discussed specific reasons for adverse credit actions when using complex algorithms. A feature attribution alone does not document the full decision process. This historical example is not current legal guidance.",
    "Model · Comparison": "Random forest, XGBoost and logistic regression use identical training folds. Logistic regression powers the scenario tool for transparent additive explanations. Cross-validation metrics are separate from holdout metrics.",
    "Model · Scenarios": "Changing duration or account categories shows how a fixed model responds to different inputs. A hypothetical change is not evidence of a real-world outcome.",
    "UCI · Labels": "German Credit contains 1,000 historical records. Class 1 means good credit and class 2 means bad credit. The score estimates class 2, not a verified probability of future default.",
    "UCI · Inputs": "Loan duration is in months and credit amount is in Deutsche Mark (DM). Existing credits count loans at this bank. Checking and savings are account categories. Missing savings information shares a code with no account.",
    "Model · SHAP": "Positive SHAP values raise the score and negative values lower it. Contributions are in log-odds, not percentage points. Add them to the baseline and apply the logistic function to recover the score. They describe associations, not causes.",
    "Model · Evaluation": "A logistic regression uses five features. ROC AUC measures ranking. Brier score measures mean squared probability error, where lower is better. Both use a stratified holdout of 200 records.",
    "Model · Limitations": "Historical data may contain bias. Excluding demographic fields cannot eliminate proxies. This demonstration has no lending threshold and must not be used for real credit decisions.",
}
