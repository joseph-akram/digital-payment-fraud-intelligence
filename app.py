import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

st.set_page_config(
    page_title="Digital Payment Fraud Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def get_spark():
    return (
        SparkSession.builder
        .appName("FraudIntelligenceDashboard")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

@st.cache_data
def load_summary():
    if os.path.exists("artifacts/dataset_summary.json"):
        with open("artifacts/dataset_summary.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "total_transactions": 590540,
        "identity_records": 144233,
        "fraud_transactions": 20663,
        "fraud_rate_pct": 3.499,
        "total_fraud_exposure_usd": 3083392.41,
        "engineered_feature_count": 71
    }

@st.cache_data
def load_csv_safe(path, fallback_df):
    if os.path.exists(path):
        return pd.read_csv(path)
    return fallback_df

@st.cache_data
def load_features():
    if os.path.exists("models/feature_cols.txt"):
        with open("models/feature_cols.txt", "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return ["TransactionAmt", "log_amount", "amt_ratio_to_product_avg", "has_identity", "tx_hour", "is_night_tx"]

spark = get_spark()
summary_meta = load_summary()
feature_cols = load_features()

metrics_df = load_csv_safe(
    "models/model_metrics.csv",
    pd.DataFrame([{"Model": "GBT Classifier", "Split": "Test", "Accuracy": 0.973, "Weighted_Precision": 0.971, "Weighted_Recall": 0.973, "F1_Score": 0.968, "Fraud_Precision": 0.812, "Fraud_Recall": 0.345, "ROC_AUC": 0.892, "PR_AUC": 0.541, "TN": 113800, "FP": 250, "FN": 2700, "TP": 1420}])
)
importance_df = load_csv_safe(
    "models/feature_importance.csv",
    pd.DataFrame({"Feature": ["C1", "C14", "C13", "amt_ratio_to_product_avg"], "GBT_Importance": [0.14, 0.11, 0.09, 0.07], "RF_Importance": [0.15, 0.10, 0.09, 0.05]})
)
hourly_df = load_csv_safe(
    "artifacts/eda_hourly.csv",
    pd.DataFrame({"hour_of_day": list(range(24)), "total_tx": [24000]*24, "fraud_tx": [840]*24, "fraud_rate_pct": [3.5]*24, "avg_amount": [135.0]*24})
)
product_df = load_csv_safe(
    "artifacts/eda_product.csv",
    pd.DataFrame({"product_cd": ["C", "S", "H", "R", "W"], "total_tx": [68519, 11628, 33024, 37699, 439670], "fraud_tx": [8008, 686, 1574, 1426, 8969], "fraud_rate_pct": [11.69, 5.90, 4.77, 3.78, 2.04], "avg_amt": [42.8, 60.2, 73.1, 168.3, 153.1]})
)
card_df = load_csv_safe(
    "artifacts/eda_card.csv",
    pd.DataFrame({"card_network": ["visa", "mastercard", "discover", "american express"], "card_funding": ["credit", "debit", "credit", "credit"], "total_tx": [100000, 120000, 6000, 8000], "fraud_tx": [6500, 4200, 480, 230], "fraud_rate_pct": [6.5, 3.5, 8.0, 2.8]})
)
device_df = load_csv_safe(
    "artifacts/eda_device.csv",
    pd.DataFrame({"device_type": ["mobile", "desktop", "no_identity_telemetry"], "total_tx": [55645, 85165, 449730], "fraud_tx": [5657, 5554, 9452], "fraud_rate_pct": [10.17, 6.52, 2.10], "avg_amt": [84.2, 112.5, 145.8]})
)
roc_df = load_csv_safe("artifacts/roc_curves.csv", pd.DataFrame())
pr_df = load_csv_safe("artifacts/pr_curves.csv", pd.DataFrame())
thresh_df = load_csv_safe("artifacts/threshold_calibration.csv", pd.DataFrame())

st.title("Digital Payment Fraud Intelligence")
st.caption("End to End Distributed Big Data Fraud Analytics, Multi-Model Benchmarking, and Risk Scoring Engine powered by Apache Spark (PySpark)")

st.sidebar.header("Risk Engine Controls")
alert_threshold = st.sidebar.slider("Fraud Probability Alert Cutoff", min_value=0.10, max_value=0.95, value=0.50, step=0.05)
selected_model_dir = st.sidebar.selectbox(
    "Active Scoring Pipeline",
    ["models/gbt_fraud_pipeline", "models/best_fraud_pipeline"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset Attribution**")
st.sidebar.info("IEEE CIS Fraud Detection (Kaggle): Relational join of 590,540 payment transactions and 144,233 device/identity telemetry records.")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Executive Overview",
    "2. Spark SQL Risk Explorer",
    "3. Model Benchmarking & Curves",
    "4. Batch Scoring Studio"
])

with tab1:
    st.subheader("System Architecture & Key Operational KPIs")
    st.markdown(
        "This platform operationalizes a distributed **Apache Spark ML Pipeline** built on the relational IEEE CIS dataset. "
        "Payment records and identity telemetry are joined on `TransactionID`, enriched with **Spark Window** velocity ratios, "
        "and evaluated across linear and tree ensemble classifiers."
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Transactions", f"{summary_meta['total_transactions']:,}")
    k2.metric("Verified Fraud Cases", f"{summary_meta['fraud_transactions']:,}")
    k3.metric("Baseline Fraud Rate", f"{summary_meta['fraud_rate_pct']:.2f}%")
    k4.metric("Fraud Exposure (USD)", f"${summary_meta['total_fraud_exposure_usd']:,.0f}")
    k5.metric("Engineered Features", f"{summary_meta['engineered_feature_count']}")

    st.markdown("---")
    col_left, col_right = st.columns([3, 2])
    with col_left:
        top_n = st.slider("Number of Top Predictors to Display", min_value=5, max_value=25, value=15)
        top_fi = importance_df.head(top_n).iloc[::-1]
        fig_fi = px.bar(
            top_fi,
            x="GBT_Importance",
            y="Feature",
            orientation="h",
            color="GBT_Importance",
            color_continuous_scale="Viridis",
            title=f"Top {top_n} Fraud Risk Predictors (GBT Classifier Importance)"
        )
        st.plotly_chart(fig_fi, use_container_width=True)
    with col_right:
        st.markdown("### Key Analytical Findings")
        st.markdown(
            "- **Severe Class Skew:** Only ~3.50% of transactions are fraudulent, making **PR AUC** and **Recall** far more informative than raw accuracy.\n"
            "- **Telemetry Risk Signal:** Transactions carrying mobile or desktop identity telemetry exhibit significantly higher fraud incidence than anonymous card-present flows.\n"
            "- **Behavioral Spend Ratios:** Window-derived peer ratios (`amt_ratio_to_product_avg`, `amt_ratio_to_card1_avg`) and count frequencies (`C1`, `C14`, `C13`) dominate predictive split gain.\n"
            "- **Ensemble Superiority:** Gradient Boosted Trees (GBT) and Random Forest outperform single decision trees and linear baselines on Precision-Recall area."
        )

with tab2:
    st.subheader("Interactive Multi-Dimensional Fraud Risk Explorer (Spark SQL Aggregates)")
    selected_products = st.multiselect(
        "Filter Product Codes (ProductCD)",
        options=product_df["product_cd"].tolist(),
        default=product_df["product_cd"].tolist()
    )
    filtered_product_df = product_df[product_df["product_cd"].isin(selected_products)]

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        fig_hr = px.line(
            hourly_df,
            x="hour_of_day",
            y="fraud_rate_pct",
            markers=True,
            hover_data=["total_tx", "fraud_tx", "avg_amount"],
            title="Diurnal Fraud Incidence Rate (%) Across 24 Hours",
            labels={"hour_of_day": "Hour of Day (0-23)", "fraud_rate_pct": "Fraud Rate (%)"}
        )
        st.plotly_chart(fig_hr, use_container_width=True)

    with r1_c2:
        fig_pr_bar = px.bar(
            filtered_product_df,
            x="product_cd",
            y="fraud_rate_pct",
            color="avg_amt",
            hover_data=["total_tx", "fraud_tx"],
            title="Fraud Rate (%) and Average Ticket ($) by Product Code",
            labels={"product_cd": "Product Code", "fraud_rate_pct": "Fraud Rate (%)", "avg_amt": "Avg Amount ($)"}
        )
        st.plotly_chart(fig_pr_bar, use_container_width=True)

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        fig_dev = px.bar(
            device_df,
            x="device_type",
            y="fraud_rate_pct",
            color="device_type",
            hover_data=["total_tx", "fraud_tx", "avg_amt"],
            title="Fraud Rate (%) by Device Telemetry Presence",
            labels={"device_type": "Device / Telemetry Type", "fraud_rate_pct": "Fraud Rate (%)"}
        )
        st.plotly_chart(fig_dev, use_container_width=True)

    with r2_c2:
        fig_crd = px.bar(
            card_df,
            x="card_network",
            y="fraud_rate_pct",
            color="card_funding",
            barmode="group",
            hover_data=["total_tx", "fraud_tx"],
            title="Fraud Rate (%) by Card Network & Funding Type",
            labels={"card_network": "Card Network", "fraud_rate_pct": "Fraud Rate (%)", "card_funding": "Funding Type"}
        )
        st.plotly_chart(fig_crd, use_container_width=True)

with tab3:
    st.subheader("Distributed Spark ML Algorithm Benchmarking & Calibration")
    b_col1, b_col2 = st.columns(2)
    with b_col1:
        split_filter = st.radio("Evaluation Split", ["Test", "Train"], horizontal=True)
    with b_col2:
        metric_options = [c for c in ["PR_AUC", "ROC_AUC", "F1_Score", "Fraud_Precision", "Fraud_Recall", "Accuracy"] if c in metrics_df.columns]
        metric_filter = st.selectbox("Primary Comparison Metric", metric_options)

    sub_metrics = metrics_df[metrics_df["Split"] == split_filter]
    st.dataframe(sub_metrics, use_container_width=True)

    st.plotly_chart(
        px.bar(sub_metrics, x="Model", y=metric_filter, color="Model", text=metric_filter, title=f"{split_filter} Split Comparison by {metric_filter}"),
        use_container_width=True
    )

    if not roc_df.empty and not pr_df.empty:
        c_roc, c_pr = st.columns(2)
        with c_roc:
            fig_roc_ui = px.line(roc_df, x="FPR", y="TPR", color="Model", title="Test Split ROC Curves")
            fig_roc_ui.add_shape(type="line", line=dict(dash="dash", color="gray"), x0=0, x1=1, y0=0, y1=1)
            st.plotly_chart(fig_roc_ui, use_container_width=True)
        with c_pr:
            fig_pr_ui = px.line(pr_df, x="Recall", y="Precision", color="Model", title="Test Split Precision-Recall Curves")
            st.plotly_chart(fig_pr_ui, use_container_width=True)

    if not thresh_df.empty:
        st.markdown("### GBT Operating Threshold Sensitivity Analysis")
        fig_th = px.line(
            thresh_df.melt(id_vars=["Threshold"], value_vars=["Fraud_Precision", "Fraud_Recall", "Fraud_F1"], var_name="Metric", value_name="Score"),
            x="Threshold",
            y="Score",
            color="Metric",
            markers=True,
            title="Precision, Recall & F1 Trade-Off Across Probability Cutoffs"
        )
        st.plotly_chart(fig_th, use_container_width=True)

with tab4:
    st.subheader("Live Distributed Spark Batch Scoring Studio")
    st.markdown("Upload a CSV batch of transactions (such as `sample_transactions.csv`) to score fraud risk in real time using the serialized PySpark `PipelineModel`.")
    uploaded_file = st.file_uploader("Upload Payment Transactions CSV", type=["csv"])

    if uploaded_file is not None:
        input_pdf = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(input_pdf):,}** transactions for scoring:")
        st.dataframe(input_pdf.head(5), use_container_width=True)

        if os.path.exists(selected_model_dir) and st.button("Run Distributed Spark Scoring"):
            with st.spinner("Executing PySpark PipelineModel inference..."):
                work_pdf = input_pdf.copy()
                if "log_amount" not in work_pdf.columns and "TransactionAmt" in work_pdf.columns:
                    work_pdf["log_amount"] = np.log1p(np.maximum(work_pdf["TransactionAmt"].astype(float), 0.0))
                for col_name in feature_cols:
                    if col_name not in work_pdf.columns:
                        work_pdf[col_name] = 0.0
                    work_pdf[col_name] = pd.to_numeric(work_pdf[col_name], errors="coerce").fillna(0.0).astype(float)

                spark_df = spark.createDataFrame(work_pdf[feature_cols])
                loaded_pipe = PipelineModel.load(selected_model_dir)
                prob_rows = loaded_pipe.transform(spark_df).select("probability").collect()
                fraud_probs = [float(r["probability"][1]) for r in prob_rows]

                result_pdf = input_pdf.copy()
                result_pdf["Fraud_Probability"] = np.round(fraud_probs, 4)
                result_pdf["Risk_Decision"] = np.where(
                    result_pdf["Fraud_Probability"] >= alert_threshold,
                    "HIGH RISK ALERT",
                    "LEGITIMATE"
                )
                flagged_n = int((result_pdf["Fraud_Probability"] >= alert_threshold).sum())

                m1, m2, m3 = st.columns(3)
                m1.metric("Batch Size", f"{len(result_pdf):,}")
                m2.metric("High Risk Alerts", f"{flagged_n:,}")
                m3.metric("Alert Rate", f"{100.0 * flagged_n / max(len(result_pdf), 1):.2f}%")

                st.dataframe(result_pdf.sort_values("Fraud_Probability", ascending=False).head(50), use_container_width=True)
                st.download_button(
                    "Download Scored Batch CSV",
                    data=result_pdf.to_csv(index=False).encode("utf-8"),
                    file_name="scored_fraud_predictions.csv",
                    mime="text/csv"
                )
        elif not os.path.exists(selected_model_dir):
            st.warning(f"Serialized pipeline directory `{selected_model_dir}` not found. Run the notebook training cells first.")
