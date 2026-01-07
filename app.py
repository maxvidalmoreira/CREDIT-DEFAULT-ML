# app.py
# Credit Scoring Decision Copilot — Streamlit (single file)
#
# What it does:
# - Upload any CSV with a binary target (0/1)
# - Auto drop common leakage columns (configurable)
# - Train & compare: Logistic Regression, Random Forest, XGBoost (optional)
# - Metrics: ROC-AUC, PR-AUC, Precision/Recall/F1, Confusion Matrix
# - Threshold-based decisioning (APPROVE / REVIEW / REJECT)
# - Export: scored CSV + trained pipeline (joblib)
#
# Run:
#   pip install -r requirements.txt
#   streamlit run app.py

import io
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import matplotlib.pyplot as plt

# Optional XGBoost
try:
    from xgboost import XGBClassifier  # type: ignore
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Credit Scoring (ML) — Portfolio", layout="wide")
st.title("Credit Scoring Decision Copilot — ML Portfolio")
st.caption("Sube un CSV → entrena Logistic / RandomForest / XGBoost → compara métricas → ajusta umbral → exporta scoring y modelo.")


# ----------------------------
# Defaults / constants
# ----------------------------
DEFAULT_LEAKY_COLS = [
    "applicant_id",
    "prob_default_true_synth",  # synthetic leakage column (if present)
]


# ----------------------------
# Utilities
# ----------------------------
def load_csv(uploaded_file) -> pd.DataFrame:
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding="latin-1")


def add_missing_flags(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for c in out.columns:
        out[f"{c}__missing"] = out[c].isna().astype(int)
    return out


def safe_predict_proba(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        z = model.decision_function(X)
        return 1 / (1 + np.exp(-z))
    raise ValueError("Model does not support probability scoring.")


def compute_metrics(y_true: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (p >= threshold).astype(int)

    roc = roc_auc_score(y_true, p) if len(np.unique(y_true)) > 1 else np.nan
    pr = average_precision_score(y_true, p) if len(np.unique(y_true)) > 1 else np.nan

    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "ROC-AUC": float(roc),
        "PR-AUC": float(pr),
        "Precision": float(prec),
        "Recall": float(rec),
        "F1": float(f1),
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
    }


def plot_roc_pr(y_true: np.ndarray, p: np.ndarray, title_prefix: str = "") -> None:
    # ROC
    fig1 = plt.figure()
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, p)
        plt.plot(fpr, tpr)
        plt.plot([0, 1], [0, 1])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{title_prefix}ROC Curve")
    else:
        plt.title(f"{title_prefix}ROC Curve (not available: single class)")
    st.pyplot(fig1)
    plt.close(fig1)

    # PR
    fig2 = plt.figure()
    if len(np.unique(y_true)) > 1:
        prec, rec, _ = precision_recall_curve(y_true, p)
        plt.plot(rec, prec)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"{title_prefix}Precision-Recall Curve")
    else:
        plt.title(f"{title_prefix}PR Curve (not available: single class)")
    st.pyplot(fig2)
    plt.close(fig2)


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_tf = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_tf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_tf, numeric_cols),
            ("cat", categorical_tf, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return pre


def decision_label(prob_default: np.ndarray, approve_thr: float, review_thr: float) -> np.ndarray:
    return np.where(
        prob_default < approve_thr,
        "APPROVE",
        np.where(prob_default < review_thr, "REVIEW", "REJECT"),
    )


# ----------------------------
# Sidebar: upload + config
# ----------------------------
st.sidebar.header("1) Data")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if not uploaded:
    st.info("Sube un CSV para comenzar (por ejemplo: credit_scoring_mx_synthetic.csv).")
    st.stop()

df0 = load_csv(uploaded)
st.subheader("Vista previa")
st.dataframe(df0.head(30), use_container_width=True)

st.sidebar.header("2) Target & Leakage")
cols = list(df0.columns)

suggest_target = "default" if "default" in cols else cols[0]
target = st.sidebar.selectbox("Target column (0/1)", cols, index=cols.index(suggest_target))

default_drop = [c for c in DEFAULT_LEAKY_COLS if c in cols and c != target]
drop_cols = st.sidebar.multiselect(
    "Columns to DROP (IDs/leakage)",
    options=[c for c in cols if c != target],
    default=default_drop,
)

if target in drop_cols:
    st.sidebar.error("No puedes dropear el target.")
    st.stop()

df = df0.drop(columns=drop_cols) if drop_cols else df0.copy()

# Validate target
uniq = df[target].dropna().unique()
if len(uniq) > 2:
    st.warning("⚠️ El target tiene más de 2 valores únicos. Esta app asume clasificación binaria (0/1).")
if len(uniq) == 2 and set(map(int, uniq)) != {0, 1}:
    st.warning("⚠️ El target parece binario pero no es exactamente {0,1}. Considera mapearlo.")

st.sidebar.header("3) Split")
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

st.sidebar.header("4) Models")
use_logit = st.sidebar.checkbox("Logistic Regression", value=True)
use_rf = st.sidebar.checkbox("Random Forest", value=True)
use_xgb = st.sidebar.checkbox("XGBoost", value=True, disabled=not XGB_AVAILABLE)
if not XGB_AVAILABLE:
    st.sidebar.caption("XGBoost no está instalado. Instala `xgboost` para habilitarlo.")

st.sidebar.header("5) Threshold / Decisioning")
threshold = st.sidebar.slider("Threshold (para Confusion Matrix)", 0.05, 0.95, 0.50, 0.01)

st.sidebar.markdown("**Decisiones**")
approve_thr = st.sidebar.slider("APPROVE if prob_default < ", 0.01, 0.50, 0.15, 0.01)
review_thr = st.sidebar.slider("REVIEW if prob_default < ", 0.10, 0.90, 0.30, 0.01)
if approve_thr >= review_thr:
    st.sidebar.warning("Ajusta umbrales: APPROVE debe ser menor que REVIEW.")

with st.sidebar.expander("Random Forest params"):
    rf_n = st.slider("n_estimators (RF)", 100, 800, 300, 50)
    rf_depth = st.slider("max_depth (RF)", 2, 30, 10, 1)
    rf_min_leaf = st.slider("min_samples_leaf (RF)", 1, 20, 2, 1)

with st.sidebar.expander("XGBoost params"):
    xgb_n = st.slider("n_estimators (XGB)", 200, 1200, 600, 50)
    xgb_depth = st.slider("max_depth (XGB)", 2, 12, 5, 1)
    xgb_lr = st.slider("learning_rate (XGB)", 0.01, 0.30, 0.08, 0.01)
    xgb_subsample = st.slider("subsample (XGB)", 0.5, 1.0, 0.9, 0.05)
    xgb_colsample = st.slider("colsample_bytree (XGB)", 0.5, 1.0, 0.9, 0.05)

# ----------------------------
# Train
# ----------------------------
st.subheader("Entrenamiento & comparación")
train_btn = st.button("🚀 Train models")

if "trained" not in st.session_state:
    st.session_state.trained = False

if train_btn:
    # Prepare
    y = df[target].astype(int)
    X_raw = df.drop(columns=[target])
    X = add_missing_flags(X_raw)

    # Split
    strat = y if y.nunique() == 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(random_state), stratify=strat
    )

    preprocessor = make_preprocessor(X_train)

    models = {}

    if use_logit:
        models["LogisticRegression"] = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )

    if use_rf:
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=int(rf_n),
            max_depth=int(rf_depth),
            min_samples_leaf=int(rf_min_leaf),
            class_weight="balanced_subsample",
            random_state=int(random_state),
            n_jobs=-1,
        )

    if use_xgb and XGB_AVAILABLE:
        pos = max(int((y_train == 1).sum()), 1)
        neg = max(int((y_train == 0).sum()), 1)
        spw = neg / pos

        models["XGBoost"] = XGBClassifier(
            n_estimators=int(xgb_n),
            max_depth=int(xgb_depth),
            learning_rate=float(xgb_lr),
            subsample=float(xgb_subsample),
            colsample_bytree=float(xgb_colsample),
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=int(random_state),
            scale_pos_weight=float(spw),
        )

    if not models:
        st.error("Selecciona al menos un modelo en la barra lateral.")
        st.stop()

    results = {}
    fitted = {}

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)

        p_test = safe_predict_proba(pipe, X_test)
        results[name] = compute_metrics(y_test.values, p_test, threshold=float(threshold))
        fitted[name] = pipe

    # Choose best by ROC-AUC then PR-AUC
    best = max(results.keys(), key=lambda k: (results[k]["ROC-AUC"], results[k]["PR-AUC"]))

    st.session_state.trained = True
    st.session_state.X_test = X_test
    st.session_state.y_test = y_test
    st.session_state.results = results
    st.session_state.pipelines = fitted
    st.session_state.best_name = best

# ----------------------------
# Results
# ----------------------------
if st.session_state.trained:
    results = st.session_state.results
    pipes = st.session_state.pipelines
    best_name = st.session_state.best_name
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test

    st.success(f"Modelos entrenados. **Mejor (auto)**: `{best_name}`")

    table = pd.DataFrame(results).T[
        ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "TP", "FP", "TN", "FN"]
    ].sort_values(["ROC-AUC", "PR-AUC"], ascending=False)
    st.dataframe(table, use_container_width=True)

    st.markdown("### Diagnóstico")
    model_to_view = st.selectbox("Ver detalles del modelo", list(results.keys()), index=list(results.keys()).index(best_name))
    pipe = pipes[model_to_view]
    p_test = safe_predict_proba(pipe, X_test)

    met = compute_metrics(y_test.values, p_test, threshold=float(threshold))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("ROC-AUC", f"{met['ROC-AUC']:.3f}" if not np.isnan(met["ROC-AUC"]) else "N/A")
    c2.metric("PR-AUC", f"{met['PR-AUC']:.3f}" if not np.isnan(met["PR-AUC"]) else "N/A")
    c3.metric("Precision", f"{met['Precision']:.3f}")
    c4.metric("Recall", f"{met['Recall']:.3f}")
    c5.metric("F1", f"{met['F1']:.3f}")

    st.markdown("#### Confusion Matrix (threshold aplicado)")
    cm = np.array([[met["TN"], met["FP"]], [met["FN"], met["TP"]]], dtype=int)
    cm_df = pd.DataFrame(cm, index=["Actual 0 (paga)", "Actual 1 (default)"], columns=["Pred 0", "Pred 1"])
    st.dataframe(cm_df, use_container_width=True)

    st.markdown("#### Curvas")
    plot_roc_pr(y_test.values, p_test, title_prefix=f"{model_to_view} — ")

    st.markdown("### Decisioning (APPROVE / REVIEW / REJECT)")
    decisions = decision_label(p_test, approve_thr, review_thr)
    preview = pd.DataFrame({"prob_default": p_test, "decision": decisions})
    st.dataframe(preview.head(30), use_container_width=True)

    st.markdown("#### Distribución de prob_default")
    fig = plt.figure()
    plt.hist(p_test, bins=30)
    plt.xlabel("prob_default")
    plt.ylabel("count")
    plt.title(f"{model_to_view} — prob_default distribution (test)")
    st.pyplot(fig)
    plt.close(fig)

    # ----------------------------
    # Export
    # ----------------------------
    st.divider()
    st.subheader("Export")

    export_model_name = st.selectbox("Modelo para exportar", list(pipes.keys()), index=list(pipes.keys()).index(best_name))
    export_pipe = pipes[export_model_name]

    # Score full dataset
    y_full = df[target].astype(int)
    X_full_raw = df.drop(columns=[target])
    X_full = add_missing_flags(X_full_raw)
    p_full = safe_predict_proba(export_pipe, X_full)

    scored = df.copy()
    scored["prob_default"] = p_full
    scored["score"] = (1000 * (1 - scored["prob_default"])).round(0).astype(int)
    scored["decision"] = decision_label(scored["prob_default"].values, approve_thr, review_thr)

    st.download_button(
        "📥 Download scored CSV",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name=f"scored_{export_model_name}.csv",
        mime="text/csv",
    )

    # Download model pipeline
    buf = io.BytesIO()
    joblib.dump(export_pipe, buf)
    buf.seek(0)
    st.download_button(
        "📦 Download trained model (joblib)",
        data=buf,
        file_name=f"model_{export_model_name}.joblib",
        mime="application/octet-stream",
    )

    # Explainability
    st.markdown("### Explicabilidad (rápida)")
    model_obj = export_pipe.named_steps["model"]
    try:
        pre = export_pipe.named_steps["preprocess"]
        feat_names = pre.get_feature_names_out()

        if hasattr(model_obj, "feature_importances_"):
            importances = model_obj.feature_importances_
            fi = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False).head(25)
            st.dataframe(fi, use_container_width=True)

            fig = plt.figure()
            plt.barh(fi["feature"][::-1], fi["importance"][::-1])
            plt.xlabel("importance")
            plt.title(f"{export_model_name} — Top 25 feature importances")
            st.pyplot(fig)
            plt.close(fig)

        elif hasattr(model_obj, "coef_"):
            coef = model_obj.coef_.ravel()
            ci = pd.DataFrame({"feature": feat_names, "coef": coef, "abs": np.abs(coef)}).sort_values("abs", ascending=False).head(25)
            st.dataframe(ci[["feature", "coef"]], use_container_width=True)

    except Exception as e:
        st.caption(f"No se pudo calcular explicabilidad: {e}")

else:
    st.info("Configura tu target/leakage y presiona **Train models**.")

st.divider()
st.caption(
    "Tip: para datos sintéticos, elimina `prob_default_true_synth` del entrenamiento (leakage). "
    "Para producción/SaaS: agrega validación temporal, monitoreo de drift y calibración."
)
