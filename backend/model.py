import pandas as pd
import os
import numpy as np

df = pd.read_csv(
    r"C:\Users\Pratham Jain\.cache\kagglehub\datasets\mlg-ulb\creditcardfraud\versions\3\creditcard.csv"
)

print(df.head())
print(df.shape)

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix,f1_score,precision_score,recall_score,accuracy_score,roc_auc_score,precision_recall_curve,auc
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import optuna

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scale_pos_weight = (y_train.value_counts()[0]/y_train.value_counts()[1])

print(f"Scale Pos Weight: {scale_pos_weight}")

# Optuna
def objective(trial):
    param = {
        "n_estimators" : trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3,10),
        "learning_rate": trial.suggest_float("learning_rate",0.01,0.3),
        "subsample": trial.suggest_float("subsample",0.6,1),
        "colsample_bytree": trial.suggest_float("colsample_bytree",0.6,1),
        "scale_pos_weight": scale_pos_weight,
        "eval_metirc": "logloss",
        "use_label_encoder": False,
        "random_state": 42
    }
    model = XGBClassifier(**param)
    model.fit(X_train,y_train)
    y_pred_proba = model.predict_proba(X_test)[:,1]
    return roc_auc_score(y_test,y_pred_proba)

study = optuna.create_study(direction="maximize")
study.optimize(objective,n_trials=50)
best_params = study.best_trial.params
print("Best Parameters:", best_params)

final_model = XGBClassifier(
    **best_params,
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42    
    )
final_model.fit(X_train,y_train)
y_pred_proba = final_model.predict_proba(X_test)[:,1]

precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-6)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"\nBest Threshold = {best_threshold:.3f}")
print(f"Precision = {precisions[best_idx]:.4f}, Recall = {recalls[best_idx]:.4f}, F1 = {f1_scores[best_idx]:.4f}")

y_pred = (y_pred_proba >= best_threshold).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred,digits=4))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("ROC-AUC Score:", roc_auc_score(y_test, y_pred_proba))
pr_auc = auc(recalls, precisions)
print("PR-AUC Score:", pr_auc)

import joblib 

joblib.dump(final_model,"model.pkl")
joblib.dump(best_threshold,"threshold.pkl")
