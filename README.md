# Digital Payment Fraud Intelligence

An end to end distributed Big Data analytics, machine learning benchmarking, and real time risk scoring platform built with **Apache Spark (PySpark)**, **Spark SQL**, **Plotly**, and **Streamlit** on the **IEEE CIS Fraud Detection** dataset.

## 1. Problem Statement & Dataset Attribution
Digital payment ecosystems process massive transaction volumes under severe class imbalance (~3.5% fraudulent activity). Traditional single-node scripts fail to scale across high-dimensional relational payment and telemetry logs.

* **Source Dataset:** [IEEE-CIS Fraud Detection (Kaggle)](https://www.kaggle.com/competitions/ieee-fraud-detection)
* **Relational Tables:**
  * `train_transaction.csv`: 590,540 payment records with monetary amounts, product codes, card metadata, address attributes, and engineered Vesta features.
  * `train_identity.csv`: 144,233 device type, browser, and network identity records joined via `TransactionID`.

## 2. Distributed Spark Architecture
1. **Cluster Tuning:** Configured `SparkSession` with Adaptive Query Execution (`AQE`), partition coalescing, and skew join optimization.
2. **Low-Level RDD & High-Level Spark SQL:** Implemented MapReduce `RDD` transformations (`map`, `filter`, `reduceByKey`, `reduce`) alongside `Spark SQL` views and `Window` functions (`partitionBy('ProductCD')` and `partitionBy('card1')`) for peer spend ratios and velocity features.
3. **Spark ML Pipelines:** Built modular `VectorAssembler -> StandardScaler -> Classifier` pipelines for **Class-Weighted Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosted Trees (GBT)**, evaluated via **PR AUC**, **ROC AUC**, **F1 Score**, and threshold sensitivity analysis.
4. **Interactive Dashboard (`app.py`):** Multi-tab Streamlit + Plotly dashboard providing executive KPIs, Spark SQL EDA filters, ROC/PR curve comparisons, and live Spark batch CSV scoring.

## 3. Repository Structure
```text
├── digital_payment_fraud_intelligence.ipynb  # Complete PySpark Big Data & ML pipeline notebook
├── app.py                                    # Interactive Streamlit & Plotly risk analytics dashboard
├── requirements.txt                          # Python package dependencies
├── sample_transactions.csv                   # 50-row sample CSV for instant dashboard batch scoring
├── models/                                   # Serialized Spark PipelineModels, metrics, and feature schema
└── artifacts/                                # Exported Spark SQL EDA tables, ROC/PR curves, and KPI metadata
```

## 4. Setup and Execution Instructions
1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train & Export Artifacts (Google Colab or Local Spark):**
   * Add your `KAGGLE_API_TOKEN` to Google Colab Secrets (or environment variables).
   * Execute all cells in `digital_payment_fraud_intelligence.ipynb` to download the dataset, train the Spark ML pipelines, and populate `models/` and `artifacts/`.
3. **Launch the Interactive Streamlit Dashboard:**
   ```bash
   streamlit run app.py
   ```
