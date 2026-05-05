import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, accuracy_score,
                             roc_auc_score, f1_score, precision_score, recall_score)
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
import pickle
import os

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_excel('E_Commerce_Dataset.xlsx', sheet_name='E_Comm')
print(f"Dataset shape: {df.shape}")
print(f"\nClass balance:\n{df['Churn'].value_counts(normalize=True).round(3)}")

df.drop(columns=["CustomerID"], inplace=True)

# ── Investigate the leakage suspect ───────────────────────────────────────────
if 'Complain' in df.columns:
    print("\n⚠️  'Complain' correlation with Churn:",
          df['Complain'].corr(df['Churn']).round(3))
    print("   Consider whether 'Complain' is available at prediction time.")
    # To run a leakage-free experiment, uncomment the next line:
    # df.drop(columns=["Complain"], inplace=True)

# ── Preprocess ────────────────────────────────────────────────────────────────
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols.remove('Churn')
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

X = df.drop(columns=["Churn"])
y = df["Churn"]

# ── Imbalance: compute class weights ──────────────────────────────────────────
classes = np.array([0, 1])
weights = compute_class_weight('balanced', classes=classes, y=y)
class_weight_dict = {0: weights[0], 1: weights[1]}
print(f"\nClass weights (balanced): {class_weight_dict}")

# ── Train/test split ──────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Model comparison with Stratified K-Fold CV ────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy', 'roc_auc', 'f1', 'precision', 'recall']

models = {
    "Random Forest (balanced)": RandomForestClassifier(
        n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, scale_pos_weight=weights[0]/weights[1],
        random_state=42, eval_metric='logloss', verbosity=0
    ),
    "Logistic Regression (baseline)": LogisticRegression(
        class_weight='balanced', max_iter=1000, random_state=42
    ),
}

print("\n── 5-Fold Cross-Validation Results ──────────────────────────────────────")
cv_results = {}
for name, clf in models.items():
    results = cross_validate(clf, X_train, y_train, cv=cv,
                             scoring=scoring, return_train_score=False)
    cv_results[name] = results
    print(f"\n{name}")
    print(f"  Accuracy  : {results['test_accuracy'].mean():.4f} ± {results['test_accuracy'].std():.4f}")
    print(f"  ROC-AUC   : {results['test_roc_auc'].mean():.4f} ± {results['test_roc_auc'].std():.4f}")
    print(f"  F1 (churn): {results['test_f1'].mean():.4f} ± {results['test_f1'].std():.4f}")
    print(f"  Precision : {results['test_precision'].mean():.4f} ± {results['test_precision'].std():.4f}")
    print(f"  Recall    : {results['test_recall'].mean():.4f} ± {results['test_recall'].std():.4f}")

# ── Final evaluation on held-out test set ─────────────────────────────────────
print("\n── Hold-out Test Set Evaluation ─────────────────────────────────────────")
best_model_name = "Random Forest (balanced)"   # update after reviewing CV results
best_model = models[best_model_name]
best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print(f"\nModel: {best_model_name}")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print(f"F1 (churn): {f1_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

# ── Feature importance ────────────────────────────────────────────────────────
feat_imp = pd.Series(best_model.feature_importances_, index=X.columns)
print("\n── Top 10 Feature Importances ──────────────────────────────────────────")
print(feat_imp.sort_values(ascending=False).head(10))

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs('model', exist_ok=True)
with open("model/churn_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("model/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)
with open("model/feature_columns.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)

print("\n✅ Model saved.")