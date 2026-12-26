import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

# ------------------------------------------------------------
# 1. Page setup
# ------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn & Retention Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Engagement & Churn Analytics")
st.caption("Banking customer retention | Exploratory analysis, segmentation and churn prediction")

RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.575

# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------
@st.cache_data
def load_csv(file):
    return pd.read_csv(file)

@st.cache_data
def load_default_csv(path):
    return pd.read_csv(path)

uploaded_file = st.sidebar.file_uploader("Upload European_Bank.csv", type=["csv", "tsv"])

try:
    if uploaded_file is not None:
        separator = "\t" if uploaded_file.name.lower().endswith(".tsv") else ","
        raw_df = pd.read_csv(uploaded_file, sep=separator)
    else:
        raw_df = load_default_csv("data/European_Bank.csv")
except FileNotFoundError:
    st.error(
        "Dataset not found. Place European_Bank.csv in the same folder as app.py "
        "or upload it using the sidebar."
    )
    st.stop()
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

required = [
    "CustomerId", "CreditScore", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
    "EstimatedSalary", "Exited"
]
missing = [c for c in required if c not in raw_df.columns]
if missing:
    st.error(f"Dataset is missing required columns: {', '.join(missing)}")
    st.stop()

df = raw_df.copy()
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[17, 25, 35, 45, 55, 65, 100],
    labels=["18-25", "26-35", "36-45", "46-55", "56-65", "Above 65"],
    include_lowest=True
)

# ------------------------------------------------------------
# 3. Train the same Random Forest workflow used in the notebook
#    - stratified fit / validation / test split
#    - preprocessing fitted on fit data only
#    - threshold selected on validation data only
# ------------------------------------------------------------
@st.cache_resource
def train_churn_model(data):
    model_df = data.copy()
    model_df["Age_Group"] = pd.cut(
        model_df["Age"],
        bins=[17, 25, 35, 45, 55, 65, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "Above 65"],
        include_lowest=True
    )

    drop_cols = ["CustomerId", "Surname", "Exited", "Churn_Status", "Year"]
    X = model_df.drop(columns=drop_cols, errors="ignore").copy()
    y = model_df["Exited"].astype(int).copy()

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.20,
        random_state=RANDOM_STATE, stratify=y_train_full
    )

    # Learn the financial-segment cutoff from fit data only.
    balance_cutoff = X_fit["Balance"].quantile(0.75)

    def add_financial_segment(part):
        part = part.copy()
        conditions = [
            (part["Balance"] >= balance_cutoff) & (part["IsActiveMember"] == 0),
            (part["Balance"] >= balance_cutoff) & (part["IsActiveMember"] == 1),
            (part["Balance"] < balance_cutoff) & (part["IsActiveMember"] == 0)
        ]
        labels = [
            "High Balance - Inactive",
            "High Balance - Active",
            "Low Balance - Inactive"
        ]
        part["Financial_Engagement_Segment"] = np.select(
            conditions, labels, default="Low Balance - Active"
        )
        return part

    X_fit = add_financial_segment(X_fit)
    X_val = add_financial_segment(X_val)
    X_test = add_financial_segment(X_test)

    categorical = [
        c for c in ["Geography", "Gender", "Age_Group", "Financial_Engagement_Segment"]
        if c in X_fit.columns
    ]
    numerical = [c for c in X_fit.columns if c not in categorical]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
        ]
    )

    X_fit_p = preprocessor.fit_transform(X_fit)
    X_val_p = preprocessor.transform(X_val)
    X_test_p = preprocessor.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_fit_p, y_fit)

    # Select threshold by validation F1-score.
    val_prob = model.predict_proba(X_val_p)[:, 1]
    thresholds = np.arange(0.20, 0.705, 0.005)
    f1_values = [
        f1_score(y_val, (val_prob >= t).astype(int), zero_division=0)
        for t in thresholds
    ]
    best_threshold_index = int(np.argmax(f1_values))
    selected_threshold = float(thresholds[best_threshold_index])
    validation_best_f1 = float(f1_values[best_threshold_index])

    # Final test evaluation is kept separate from threshold selection.
    test_prob = model.predict_proba(X_test_p)[:, 1]
    test_pred = (test_prob >= selected_threshold).astype(int)
    metrics = {
        "threshold": selected_threshold,
        "validation_f1": validation_best_f1,
        "fit_rows": len(y_fit),
        "validation_rows": len(y_val),
        "test_rows": len(y_test),
        "balance_cutoff": float(balance_cutoff),
        "accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "f1": f1_score(y_test, test_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, test_prob),
        "pr_auc": average_precision_score(y_test, test_prob),
        "confusion_matrix": confusion_matrix(y_test, test_pred, labels=[0, 1]),
        "test_support": len(y_test)
    }

    return model, preprocessor, balance_cutoff, selected_threshold, metrics, X.columns.tolist()

with st.spinner("Preparing the churn model and evaluating it..."):
    model, preprocessor, balance_cutoff, selected_threshold, model_metrics, model_columns = train_churn_model(df)

# ------------------------------------------------------------
# 4. Sidebar filters
# ------------------------------------------------------------
st.sidebar.header("Dashboard filters")
geographies = sorted(df["Geography"].dropna().unique().tolist())
selected_geographies = st.sidebar.multiselect(
    "Geography", geographies, default=geographies
)
activity_options = {"All": None, "Active": 1, "Inactive": 0}
selected_activity = st.sidebar.selectbox("Activity status", list(activity_options.keys()))
min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
age_range = st.sidebar.slider("Age range", min_age, max_age, (min_age, max_age))

filtered = df[
    df["Geography"].isin(selected_geographies)
    & df["Age"].between(age_range[0], age_range[1])
].copy()
if activity_options[selected_activity] is not None:
    filtered = filtered[filtered["IsActiveMember"] == activity_options[selected_activity]]

if filtered.empty:
    st.warning("No customers match the selected filters. Adjust the filters in the sidebar.")
    st.stop()

filtered["Customer_Status"] = filtered["Exited"].map({0: "Retained", 1: "Churned"})
filtered["Activity_Status"] = filtered["IsActiveMember"].map({0: "Inactive", 1: "Active"})

# ------------------------------------------------------------
# 5. Executive overview
# ------------------------------------------------------------
st.header("Executive Overview")
total_customers = len(filtered)
churned_customers = int(filtered["Exited"].sum())
retained_customers = total_customers - churned_customers
churn_rate = filtered["Exited"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{total_customers:,}")
c2.metric("Churned customers", f"{churned_customers:,}")
c3.metric("Churn rate", f"{churn_rate:.1%}")
c4.metric("Retention rate", f"{1-churn_rate:.1%}")

left, right = st.columns(2)
with left:
    status_counts = filtered["Customer_Status"].value_counts().rename_axis("Status").reset_index(name="Customers")
    fig = px.pie(status_counts, names="Status", values="Customers", hole=0.55,
                 title="Customer status distribution")
    st.plotly_chart(fig, use_container_width=True)
with right:
    geo_summary = filtered.groupby("Geography", as_index=False).agg(
        Customers=("Exited", "size"), Churn_Rate=("Exited", "mean")
    )
    geo_summary["Churn_Rate"] *= 100
    fig = px.bar(geo_summary, x="Geography", y="Churn_Rate",
                 text=geo_summary["Churn_Rate"].map(lambda x: f"{x:.1f}%"),
                 title="Churn rate by geography", labels={"Churn_Rate": "Churn rate (%)"})
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# 6. Customer engagement and product utilization
# ------------------------------------------------------------
st.header("Customer Engagement & Product Utilization")
tab1, tab2, tab3 = st.tabs(["Engagement", "Product usage", "Customer segments"])

with tab1:
    activity_summary = filtered.groupby("Activity_Status", as_index=False).agg(
        Customers=("Exited", "size"), Churn_Rate=("Exited", "mean")
    )
    activity_summary["Churn_Rate"] *= 100
    fig = px.bar(activity_summary, x="Activity_Status", y="Churn_Rate",
                 text=activity_summary["Churn_Rate"].map(lambda x: f"{x:.1f}%"),
                 title="Churn rate: active vs inactive customers",
                 labels={"Churn_Rate": "Churn rate (%)", "Activity_Status": "Activity"})
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(activity_summary.rename(columns={
        "Activity_Status": "Activity status",
        "Customers": "Customers",
        "Churn_Rate": "Churn rate (%)"
    }).round(2), use_container_width=True, hide_index=True)

with tab2:
    product_summary = filtered.groupby("NumOfProducts", as_index=False).agg(
        Customers=("Exited", "size"), Churn_Rate=("Exited", "mean")
    )
    product_summary["Churn_Rate"] *= 100
    fig = px.bar(product_summary, x="NumOfProducts", y="Churn_Rate",
                 text=product_summary["Churn_Rate"].map(lambda x: f"{x:.1f}%"),
                 hover_data=["Customers"], title="Churn rate by number of products",
                 labels={"NumOfProducts": "Number of products", "Churn_Rate": "Churn rate (%)"})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Check customer counts before interpreting rates for product groups with few customers.")

with tab3:
    filtered["Age_Group"] = pd.cut(
        filtered["Age"], bins=[17, 25, 35, 45, 55, 65, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "Above 65"],
        include_lowest=True
    )
    segment_choice = st.selectbox("Segment dimension", ["Age_Group", "Gender", "Geography"])
    seg = filtered.groupby(segment_choice, observed=False, as_index=False).agg(
        Customers=("Exited", "size"), Churn_Rate=("Exited", "mean")
    )
    seg["Churn_Rate"] *= 100
    fig = px.bar(seg, x=segment_choice, y="Churn_Rate", hover_data=["Customers"],
                 title=f"Churn rate by {segment_choice}",
                 labels={"Churn_Rate": "Churn rate (%)"})
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# 7. Model performance
# ------------------------------------------------------------
st.header("Churn Model Performance")
st.caption("Random Forest | Validation-selected threshold | Metrics calculated once on the held-out test set. The workflow mirrors Customer_Churn_Notebook_Ready.ipynb.")

m = model_metrics
k1, k2, k3 = st.columns(3)
k1.metric("Accuracy", f"{m['accuracy']:.2%}")
k2.metric("Precision", f"{m['precision']:.2%}")
k3.metric("Recall", f"{m['recall']:.2%}")
k4, k5, k6 = st.columns(3)
k4.metric("F1-score", f"{m['f1']:.2%}")
k5.metric("ROC-AUC", f"{m['roc_auc']:.2%}")
k6.metric("PR-AUC", f"{m['pr_auc']:.2%}")

with st.expander("Model evaluation details and reproducibility"):
    st.write(f"Validation-selected threshold: **{m['threshold']:.3f}**")
    st.write(f"Best validation F1-score: **{m['validation_f1']:.4f}**")
    st.write(f"Data split: **{m['fit_rows']:,} fit / {m['validation_rows']:,} validation / {m['test_rows']:,} test**")
    st.write(f"Training-only 75th percentile balance cutoff: **{m['balance_cutoff']:,.2f}**")
    st.write("The test set is used only for final evaluation. The threshold is selected using validation data.")

cm = m["confusion_matrix"]
cm_df = pd.DataFrame(cm, index=["Actual retained", "Actual churned"],
                     columns=["Predicted retained", "Predicted churned"])
left, right = st.columns([1, 1])
with left:
    fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                    x=["Predicted retained", "Predicted churned"],
                    y=["Actual retained", "Actual churned"],
                    title=f"Test confusion matrix (threshold {m['threshold']:.3f})")
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.write("**Confusion matrix interpretation**")
    st.write(f"- Correctly identified retained customers: **{cm[0,0]:,}**")
    st.write(f"- Retained customers flagged for outreach: **{cm[0,1]:,}**")
    st.write(f"- Churned customers missed: **{cm[1,0]:,}**")
    st.write(f"- Churned customers identified: **{cm[1,1]:,}**")
    st.write(f"- Validation-selected threshold: **{m['threshold']:.3f}**")
    st.caption("Precision and recall should be balanced against the bank's outreach capacity and campaign costs.")

# ------------------------------------------------------------
# 8. Individual customer risk prediction
# ------------------------------------------------------------
st.header("Individual Customer Churn Prediction")
st.write("Enter customer attributes to estimate churn probability. This is a decision-support signal, not a certainty.")

with st.form("customer_prediction_form"):
    p1, p2, p3 = st.columns(3)
    with p1:
        credit_score = st.number_input("Credit score", 300, 850, 650)
        geography = st.selectbox("Geography", sorted(df["Geography"].dropna().unique()))
        gender = st.selectbox("Gender", sorted(df["Gender"].dropna().unique()))
    with p2:
        age = st.number_input("Age", 18, 100, 40)
        tenure = st.number_input("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Account balance", min_value=0.0, value=100000.0, step=1000.0)
    with p3:
        products = st.selectbox("Number of products", [1, 2, 3, 4], index=0)
        has_card = st.selectbox("Has credit card?", ["Yes", "No"])
        active = st.selectbox("Active member?", ["Yes", "No"])
    salary = st.number_input("Estimated salary", min_value=0.0, value=100000.0, step=1000.0)
    submitted = st.form_submit_button("Estimate churn risk", type="primary")

if submitted:
    age_group = pd.cut(
        pd.Series([age]), bins=[17, 25, 35, 45, 55, 65, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "Above 65"],
        include_lowest=True
    ).iloc[0]
    active_value = 1 if active == "Yes" else 0
    card_value = 1 if has_card == "Yes" else 0
    if balance >= balance_cutoff and active_value == 0:
        financial_segment = "High Balance - Inactive"
    elif balance >= balance_cutoff and active_value == 1:
        financial_segment = "High Balance - Active"
    elif balance < balance_cutoff and active_value == 0:
        financial_segment = "Low Balance - Inactive"
    else:
        financial_segment = "Low Balance - Active"

    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": card_value,
        "IsActiveMember": active_value,
        "EstimatedSalary": salary,
        "Age_Group": age_group,
        "Financial_Engagement_Segment": financial_segment
    }])
    customer = customer[model_columns + ["Financial_Engagement_Segment"]] if "Financial_Engagement_Segment" not in model_columns else customer[model_columns]
    customer_processed = preprocessor.transform(customer)
    churn_probability = float(model.predict_proba(customer_processed)[0, 1])
    is_high_risk = churn_probability >= selected_threshold

    st.subheader("Prediction result")
    st.metric("Estimated churn probability", f"{churn_probability:.1%}")
    if is_high_risk:
        st.warning("Above the selected model threshold: consider reviewing this customer for retention outreach.")
    else:
        st.success("Below the selected model threshold: routine engagement may be appropriate.")
    st.caption(f"Classification threshold: {selected_threshold:.3f}. The probability is a model estimate, not a guarantee.")

# ------------------------------------------------------------
# 9. Business insights and suggested actions
# ------------------------------------------------------------
st.header("Business Insights & Suggested Actions")
st.caption(
    "Insights below are calculated from the customers currently selected in the sidebar. "
    "Model evaluation metrics above remain fixed on the untouched test set."
)

# Calculate churn rates for a segment and ignore very small groups when ranking.
def summarize_churn_segment(data, column, label):
    summary = data.groupby(column, dropna=False, observed=False).agg(
        Customers=("Exited", "size"),
        Churned=("Exited", "sum"),
        Churn_Rate=("Exited", "mean")
    ).reset_index()
    summary = summary[summary["Customers"] >= 30].copy()
    if summary.empty:
        return None
    summary["Churn_Rate"] = summary["Churn_Rate"] * 100
    summary = summary.rename(columns={column: label})
    return summary.sort_values("Churn_Rate", ascending=False)

insight_segments = []
filtered_for_insights = filtered.copy()
filtered_for_insights["Age_Group"] = pd.cut(
    filtered_for_insights["Age"],
    bins=[17, 25, 35, 45, 55, 65, 100],
    labels=["18-25", "26-35", "36-45", "46-55", "56-65", "Above 65"],
    include_lowest=True
)

segment_specs = [
    ("Activity_Status", "Activity status"),
    ("Geography", "Geography"),
    ("Age_Group", "Age group"),
    ("NumOfProducts", "Number of products")
]
for column, label in segment_specs:
    segment_summary = summarize_churn_segment(filtered_for_insights, column, label)
    if segment_summary is not None:
        insight_segments.append((label, segment_summary))

if insight_segments:
    insight_cols = st.columns(2)
    for index, (label, summary) in enumerate(insight_segments):
        with insight_cols[index % 2]:
            st.subheader(f"Churn by {label.lower()}")
            display_summary = summary.copy()
            display_summary["Churn rate"] = display_summary.pop("Churn_Rate").map(lambda value: f"{value:.1f}%")
            display_summary = display_summary.rename(columns={
                "Customers": "Customers", "Churned": "Churned customers"
            })
            st.dataframe(display_summary, use_container_width=True, hide_index=True)

    st.subheader("Suggested business interpretation")
    recommendations = []
    for label, summary in insight_segments:
        highest = summary.iloc[0]
        segment_name = str(highest[label])
        rate = float(highest["Churn_Rate"])
        count = int(highest["Customers"])
        if label == "Activity status":
            action = (
                "Test personalized re-engagement, service check-ins and digital activity prompts. "
                "Compare campaign response with a control group."
            )
        elif label == "Geography":
            action = (
                "Review regional customer feedback, service experience and product suitability. "
                "Validate the pattern with local teams before changing market strategy."
            )
        elif label == "Age group":
            action = (
                "Explore customer needs and service preferences for this age group. "
                "Test support or communication improvements without assuming age causes churn."
            )
        else:
            action = (
                "Review product fit, pricing and customer support for this product group. "
                "Check group size and customer context before proposing a product change."
            )
        recommendations.append(
            f"**{label}: {segment_name}** has the highest observed churn rate among "
            f"the displayed groups ({rate:.1f}%, {count:,} customers). {action}"
        )
    for recommendation in recommendations:
        st.markdown(f"- {recommendation}")
else:
    st.info("No segment has at least 30 customers under the current filters. Broaden the filters to view segment-level insights.")

# Translate the fixed held-out test confusion matrix into operational workload.
st.subheader("What the model results mean for retention teams")
tn, fp, fn, tp = [int(value) for value in cm.ravel()]
actual_churners = fn + tp
predicted_churners = fp + tp
outreach_precision = tp / predicted_churners if predicted_churners else 0.0
churn_detection_rate = tp / actual_churners if actual_churners else 0.0
missed_churn_rate = fn / actual_churners if actual_churners else 0.0

b1, b2, b3 = st.columns(3)
b1.metric("Customers flagged for outreach", f"{predicted_churners:,}")
b2.metric("Flagged customers who churned", f"{outreach_precision:.1%}")
b3.metric("Churners detected", f"{churn_detection_rate:.1%}")

st.markdown(
    f"On the held-out test set, the model correctly identified **{tp:,} of {actual_churners:,} "
    f"customers who churned** and missed **{fn:,}**. It also flagged **{fp:,} retained customers** "
    "for possible outreach. These flagged retained customers represent potential unnecessary "
    "contact, not confirmed losses."
)
st.markdown(
    "**Suggested action:** use the model score to prioritize human-reviewed retention outreach, "
    "then monitor contact rate, campaign acceptance, retained revenue and cost per retained customer. "
    "Review the threshold if outreach capacity or the relative cost of missed churn changes."
)
st.warning(
    "These findings are descriptive and observational. They identify patterns for investigation; "
    "they do not establish that a customer characteristic causes churn or guarantee that an intervention will prevent it."
)

st.subheader("Download filtered customer data")
download_df = filtered.copy()
csv_bytes = download_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download filtered data as CSV",
    data=csv_bytes,
    file_name="filtered_customer_churn_data.csv",
    mime="text/csv"
)

with st.expander("Data quality snapshot"):
    st.write(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    st.write(f"Missing values: {int(df.isna().sum().sum()):,}")
    st.write(f"Duplicate rows: {int(df.duplicated().sum()):,}")
    st.dataframe(df.head(10), use_container_width=True)
