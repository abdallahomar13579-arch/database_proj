"""Database + Machine Learning integration (PostgreSQL + scikit-learn).
Steps: 1) load dataset INTO the DB  2) query it FROM the DB  3) preprocess
4) train/test  5) write predictions + metrics BACK to the DB  6) read them back.
Dataset: Breast Cancer Wisconsin (Diagnostic) - on Kaggle and bundled with scikit-learn.
"""
import json, os, time
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

URL = os.getenv("DB_URL", "postgresql+psycopg2://mluser:mlpass@localhost:5432/mldb")
engine = create_engine(URL)

# ---------- 1. Create schema and import the dataset into the DB ----------
with engine.begin() as c:
    c.execute(text(open("schema.sql").read()))
    c.execute(text("TRUNCATE predictions, model_runs, patients_json, patients RESTART IDENTITY CASCADE"))

raw = load_breast_cancer(as_frame=True)
df = raw.frame.copy()
ren = {}
for c in raw.frame.columns[:-1]:
    base = c.replace(" ", "_")
    if base.endswith("_error"):
        ren[c] = "se_" + base[:-6]
    else:
        ren[c] = base  # mean_* / worst_*
df = raw.frame.rename(columns=ren)
df["diagnosis"] = (1 - df["target"]).astype(int)          # sklearn: 0=malignant -> we use 1=malignant
df = df.drop(columns="target")
df.insert(0, "id", range(1, len(df) + 1))

df.to_sql("patients", engine, if_exists="append", index=False)
feature_cols = [c for c in df.columns if c not in ("id", "diagnosis")]
json_rows = [{"id": int(r["id"]), "doc": json.dumps(r.drop("id").to_dict())}
             for _, r in df.iterrows()]
with engine.begin() as c:
    c.execute(text("INSERT INTO patients_json(id, doc) VALUES (:id, CAST(:doc AS JSONB))"), json_rows)
print(f"Loaded {len(df)} rows into patients and patients_json")

# ---------- 2. Retrieve data for the model: relational (SQL) ----------
t0 = time.perf_counter()
data = pd.read_sql(text("SELECT * FROM patients ORDER BY id"), engine)
t_rel = time.perf_counter() - t0

# Same data from JSONB documents, for the data-structure comparison
t0 = time.perf_counter()
sel = ", ".join(f"(doc->>'{c}')::float8 AS {c}" for c in feature_cols)
data_json = pd.read_sql(text(f"SELECT id, {sel}, (doc->>'diagnosis')::float8::int AS diagnosis FROM patients_json ORDER BY id"), engine)
t_json = time.perf_counter() - t0
print(f"Query time  relational: {t_rel*1000:.1f} ms | JSONB: {t_json*1000:.1f} ms")

# ---------- 3. Preprocessing ----------
print("Missing values:", int(data.isna().sum().sum()), "| duplicate rows:", int(data.drop(columns='id').duplicated().sum()))
X, y, ids = data[feature_cols], data["diagnosis"], data["id"]
X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
    X, y, ids, test_size=0.25, stratify=y, random_state=42)

# ---------- 4. Train / test (scaling + Random Forest) ----------
model = Pipeline([("scale", StandardScaler()),
                  ("rf", RandomForestClassifier(n_estimators=200, random_state=42))])
t0 = time.perf_counter(); model.fit(X_tr, y_tr); t_train = time.perf_counter() - t0
pred = model.predict(X_te); proba = model.predict_proba(X_te)[:, 1]

m = dict(accuracy=accuracy_score(y_te, pred), precision=precision_score(y_te, pred),
         recall=recall_score(y_te, pred), f1=f1_score(y_te, pred), roc_auc=roc_auc_score(y_te, proba))
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
print({k: round(v, 4) for k, v in m.items()}, f"| TN={tn} FP={fp} FN={fn} TP={tp} | train {t_train:.2f}s")

# ---------- 5. Write results BACK to the database ----------
with engine.begin() as c:
    run_id = c.execute(text("""INSERT INTO model_runs(algorithm, accuracy, precision_score, recall, f1, roc_auc, train_rows, test_rows)
        VALUES ('RandomForest(200)+StandardScaler', :a, :p, :r, :f, :u, :tr, :te) RETURNING run_id"""),
        dict(a=m["accuracy"], p=m["precision"], r=m["recall"], f=m["f1"], u=m["roc_auc"],
             tr=len(X_tr), te=len(X_te))).scalar()
risk = pd.cut(proba, [-0.01, 0.33, 0.66, 1.01], labels=["LOW", "MEDIUM", "HIGH"]).astype(str)
out = pd.DataFrame({"patient_id": id_te.values, "run_id": run_id, "predicted_label": pred,
                    "malignant_probability": proba, "actual_label": y_te.values, "risk_class": risk})
out.to_sql("predictions", engine, if_exists="append", index=False)

# ---------- 6. Display the stored model output from the DB ----------
print(pd.read_sql(text("""SELECT p.id, p.patient_id, p.malignant_probability, p.risk_class, p.predicted_label, p.actual_label
                          FROM predictions p WHERE run_id=:r ORDER BY malignant_probability DESC LIMIT 5"""), engine, params={"r": run_id}))
print(pd.read_sql(text("SELECT risk_class, COUNT(*) n FROM predictions GROUP BY risk_class ORDER BY 1"), engine))
