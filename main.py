import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
import pickle
import os

# Load the dataset
df = pd.read_excel('E_Commerce_Dataset.xlsx', sheet_name='E_Comm')
print(f"Dataset shape: {df.shape}")

# drop the 'CustomerID' column as it is not useful for prediction
df.drop(columns=["CustomerID"], inplace=True)

# handle missing values by filling them with the mean of the respective columns
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols.remove('Churn')
for col in num_cols:
    df[col]= df[col].fillna(df[col].median())

# Encode categorical variables
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Split the data into features and target variable
X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train,y_train)

#evaluate the model
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

print("\n── Model Evaluation ──────────────────────────────")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Feature importance
feat_imp = pd.Series(model.feature_importances_,index=X.columns)
print("\n── Feature Importance ───────────────────────────")
print(feat_imp.sort_values(ascending=False).head(10))


# Save the model and label encoders
os.makedirs('model', exist_ok=True)
with open("model/churn_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)
with open("model/feature_columns.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)

print("\n✅ Model saved to model/churn_model.pkl")
print("✅  Encoders saved to model/label_encoders.pkl")
print("✅  Feature list saved to model/feature_columns.pkl")