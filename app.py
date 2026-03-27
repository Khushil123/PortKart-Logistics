
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc

import plotly.express as px
import plotly.graph_objects as go

from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="PortKart Logistics", layout="wide")

st.title("🚚 PortKart Logistics — Analytics Dashboard")

# ---------------------------
# Helpers
# ---------------------------
def detect_columns(df):
    target_col = "will_choose_portkart" if "will_choose_portkart" in df.columns else None
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    if target_col in categorical_cols:
        categorical_cols.remove(target_col)

    return target_col, numeric_cols, categorical_cols

def build_preprocessor(numeric_cols, categorical_cols):
    num_pipe = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline(steps=[
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols)
        ],
        remainder="drop"
    )
    return pre

def get_feature_names(preprocessor, numeric_cols, categorical_cols):
    names = []
    # numeric
    names.extend(numeric_cols)
    # categorical
    if len(categorical_cols) > 0:
        ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
        cat_names = ohe.get_feature_names_out(categorical_cols).tolist()
        names.extend(cat_names)
    return names

# ---------------------------
# Load data
# ---------------------------
uploaded = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded is None:
    st.info("Upload your PortKart dataset CSV to proceed.")
    st.stop()

df = pd.read_csv(uploaded)
st.subheader("Data Preview")
st.dataframe(df.head(), use_container_width=True)

# Basic cleaning
df = df.dropna().copy()

target_col, numeric_cols, categorical_cols = detect_columns(df)

if target_col is None:
    st.error("Target column 'will_choose_portkart' not found in dataset.")
    st.stop()

# Ensure target is binary numeric
if df[target_col].dtype == 'object':
    df[target_col] = df[target_col].map({"Yes":1, "No":0, "Maybe":1}).fillna(0).astype(int)

# ---------------------------
# EDA — Descriptive & Diagnostic
# ---------------------------
st.header("📊 Descriptive & Diagnostic Analysis")

colA, colB, colC = st.columns(3)
colA.metric("Total Records", len(df))
if "monthly_spend_value" in df.columns:
    colB.metric("Avg Monthly Spend (₹)", int(df["monthly_spend_value"].mean()))
colC.metric("% Likely to Choose", f"{(df[target_col].mean()*100):.1f}%")

# Distributions
if "industry" in df.columns:
    fig_ind = px.histogram(df, x="industry", title="Industry Distribution")
    st.plotly_chart(fig_ind, use_container_width=True)

if "challenge" in df.columns:
    fig_ch = px.histogram(df, x="challenge", color=target_col, barmode="group", title="Challenges vs Choice")
    st.plotly_chart(fig_ch, use_container_width=True)

if "monthly_spend_value" in df.columns:
    fig_sp = px.histogram(df, x="monthly_spend_value", nbins=30, title="Monthly Spend Distribution")
    st.plotly_chart(fig_sp, use_container_width=True)

# ---------------------------
# Prepare data for models
# ---------------------------
X = df.drop(columns=[target_col])
y = df[target_col]

pre = build_preprocessor(numeric_cols, categorical_cols)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ---------------------------
# Classification
# ---------------------------
st.header("🤖 Classification — Will Customer Choose PortKart?")

clf = Pipeline(steps=[
    ("pre", pre),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42))
])

clf.fit(X_train, y_train)
preds = clf.predict(X_test)
probs = clf.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, preds)
prec = precision_score(y_test, preds, zero_division=0)
rec = recall_score(y_test, preds, zero_division=0)
f1 = f1_score(y_test, preds, zero_division=0)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{acc:.3f}")
m2.metric("Precision", f"{prec:.3f}")
m3.metric("Recall", f"{rec:.3f}")
m4.metric("F1 Score", f"{f1:.3f}")

# ROC
fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)
fig_roc = go.Figure()
fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC={roc_auc:.3f})'))
fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Baseline'))
fig_roc.update_layout(title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR")
st.plotly_chart(fig_roc, use_container_width=True)

# Feature importance (aligned with OHE)
try:
    feature_names = get_feature_names(clf.named_steps["pre"], numeric_cols, categorical_cols)
    importances = clf.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi = fi.sort_values("importance", ascending=False).head(20)
    fig_fi = px.bar(fi, x="feature", y="importance", title="Top Feature Importances")
    st.plotly_chart(fig_fi, use_container_width=True)
except Exception as e:
    st.warning("Feature importance could not be computed.")

# ---------------------------
# Regression (if available)
# ---------------------------
if "monthly_spend_value" in df.columns:
    st.header("💰 Regression — Predict Monthly Spend")

    y_reg = df["monthly_spend_value"]
    X_reg = df.drop(columns=["monthly_spend_value"])

    num_cols_r = X_reg.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols_r = X_reg.select_dtypes(include=['object','category','bool']).columns.tolist()

    pre_r = build_preprocessor(num_cols_r, cat_cols_r)

    Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    reg = Pipeline(steps=[
        ("pre", pre_r),
        ("model", RandomForestRegressor(n_estimators=200, random_state=42))
    ])

    reg.fit(Xr_train, yr_train)
    preds_reg = reg.predict(Xr_test)

    st.write("Sample Predictions:", preds_reg[:10])

# ---------------------------
# Clustering
# ---------------------------
st.header("🧩 Clustering — Customer Segments")

# Use preprocessor to transform X for clustering
X_transformed = pre.fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_transformed)

df_cluster = df.copy()
df_cluster["cluster"] = clusters

# visualize using first two principal-like dims (fallback: first two transformed columns)
try:
    # Use first two columns for simple viz
    x0 = X_transformed[:,0]
    x1 = X_transformed[:,1]
    viz_df = pd.DataFrame({"x0": x0, "x1": x1, "cluster": clusters})
    fig_cl = px.scatter(viz_df, x="x0", y="x1", color="cluster", title="Cluster Visualization (2D)")
    st.plotly_chart(fig_cl, use_container_width=True)
except Exception:
    st.write("Clustering visualization unavailable.")

# ---------------------------
# Association Rules (Proper OHE on selected categorical columns)
# ---------------------------
st.header("🔗 Association Rules (Support, Confidence, Lift)")

assoc_cols = [c for c in ["transport_mode","speed_importance","storage","express_pref","challenge"] if c in df.columns]

if len(assoc_cols) >= 2:
    df_assoc = df[assoc_cols].copy().astype(str)
    df_ohe = pd.get_dummies(df_assoc)

    frequent = apriori(df_ohe, min_support=0.1, use_colnames=True)
    if len(frequent) > 0:
        rules = association_rules(frequent, metric="confidence", min_threshold=0.5)
        if len(rules) > 0:
            rules = rules.sort_values(by="lift", ascending=False)
            st.dataframe(rules[["antecedents","consequents","support","confidence","lift"]].head(20), use_container_width=True)
        else:
            st.info("No strong rules found with current thresholds.")
    else:
        st.info("No frequent itemsets found with current support.")
else:
    st.info("Not enough suitable categorical columns for association rules.")

# ---------------------------
# New Customer Prediction UI (Proper types)
# ---------------------------
st.header("🧾 Predict New Customer")

input_data = {}
for col in X.columns:
    if col in categorical_cols:
        options = df[col].astype(str).unique().tolist()
        input_data[col] = st.selectbox(col, options)
    else:
        val = float(df[col].median()) if col in df.columns else 0.0
        input_data[col] = st.number_input(col, value=float(val))

if st.button("Predict"):
    input_df = pd.DataFrame([input_data])
    pred = clf.predict(input_df)[0]
    prob = clf.predict_proba(input_df)[0][1]
    st.success(f"Prediction: {int(pred)} (1=Likely, 0=Not Likely)")
    st.info(f"Probability of Choosing PortKart: {prob:.2f}")
