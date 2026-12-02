# Step 2: train on 2013, evaluate on 2014, save risk_model_xgb.pkl
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score, precision_recall_curve)

KEY = ["code_module", "code_presentation", "id_student"]
df = pd.read_pickle("/tmp/masar_app/dataset.pkl")
train = df[df["code_presentation"].str.startswith("2013")]
test = df[df["code_presentation"].str.startswith("2014")]
drop = KEY + ["target"]
X_train, y_train = train.drop(columns=drop), train["target"]
X_test, y_test = test.drop(columns=drop), test["target"]
median_score = X_train["avg_score"].median()
X_train = X_train.assign(avg_score=X_train["avg_score"].fillna(median_score))
X_test = X_test.assign(avg_score=X_test["avg_score"].fillna(median_score))
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

spw = (y_train == 0).sum() / (y_train == 1).sum()
params = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="auc",
              tree_method="hist", random_state=42, n_jobs=-1)

oof = cross_val_predict(xgb.XGBClassifier(**params), X_train, y_train,
                        cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        method="predict_proba")[:, 1]
p, r, t = precision_recall_curve(y_train, oof)
f1s = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-9)
threshold = float(t[np.argmax(f1s)])

model = xgb.XGBClassifier(**params).fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= threshold).astype(int)
print(f"train {len(train)} test {len(test)}")
print(f"AUC {roc_auc_score(y_test, proba):.4f}  thr {threshold:.3f}  "
      f"P {precision_score(y_test, pred):.3f}  R {recall_score(y_test, pred):.3f}  "
      f"F1 {f1_score(y_test, pred):.3f}")

joblib.dump({"model": model, "features": list(X_train.columns),
             "threshold": threshold, "median_avg_score": float(median_score),
             "cutoff_days": 60,
             "metrics": {"auc": float(roc_auc_score(y_test, proba)),
                         "f1": float(f1_score(y_test, pred))}},
            "/tmp/masar_app/risk_model_xgb.pkl")
print("saved risk_model_xgb.pkl")
