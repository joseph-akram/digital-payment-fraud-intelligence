<div align="center">

# 🛡️ FinTrace Digital Payment Fraud Intelligence

**Distributed Big Data Analytics, Spark ML Benchmarking & Real Time Risk Scoring**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-PySpark%20%26%20SQL-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Visual%20Analytics-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![GitHub](https://img.shields.io/badge/GitHub-joseph--akram-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/joseph-akram)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](#license)

*An end to end distributed big data engineering and machine learning pipeline designed to detect fraudulent payment activity under severe class imbalance and deliver real time risk intelligence.*

[Overview](#overview) · [Architecture](#distributed-spark-architecture) · [Pipelines & Outputs](#pipelines-and-analytical-outputs) · [Structure](#repository-structure) · [How to Run](#how-to-run) · [Author](#author) · [License](#license)

</div>

---

## Overview

Digital payment ecosystems process high volume transaction streams where fraudulent activity typically accounts for a small fraction of total records (~3.5% in the reference IEEE CIS benchmark). Single node processing scripts quickly hit memory and compute bottlenecks when joining relational payment tables, engineering behavioral velocity features, and benchmarking multiple classifiers.

This project implements a distributed **PySpark** and **Spark SQL** analytics pipeline paired with **Spark ML** classification models and an interactive **Streamlit + Plotly** dashboard (`app.py`) for exploratory analysis, model comparison, and batch risk scoring.

### Dataset Overview

| Component | Scope & Role | Key Attributes |
| :--- | :--- | :--- |
| [IEEE CIS Fraud Detection (Kaggle)](https://www.kaggle.com/competitions/ieee-fraud-detection) | Primary fraud detection benchmark dataset | Imbalanced real world digital payment & identity records |
| `train_transaction.csv` | 590,540 transaction records | Transaction amounts, `ProductCD`, card metadata, address fields, Vesta features |
| `train_identity.csv` | 144,233 identity records joined on `TransactionID` | Device type, browser metadata, and network identity attributes |
| `sample_transactions.csv` | 50 row sample dataset | Instant batch risk scoring inside the Streamlit dashboard |

---

## Distributed Spark Architecture

```text
+-----------------------------------------------------------------------+
|                       IEEE CIS Fraud Dataset                          |
|         train_transaction.csv (590,540) + train_identity.csv          |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                  SparkSession & Cluster Tuning                        |
|      Adaptive Query Execution (AQE) | Coalescing | Skew Join Opt.   |
+-----------------------------------+-----------------------------------+
                                    |
                 +------------------+------------------+
                 v                                     v
+---------------------------------+   +---------------------------------+
|   Low Level RDD Transformations |   |   Spark SQL & Window Analytics  |
| map, filter, reduceByKey, reduce|   | SQL Views, ProductCD & card1    |
| distributed aggregations        |   | velocity & peer spend ratios    |
+----------------+----------------+   +----------------+----------------+
                 |                                     |
                 +------------------+------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|              Spark ML Pipelines (VectorAssembler -> Scaler)           |
|   Class Weighted Logistic Regression | Decision Tree | Random Forest  |
|                       Gradient Boosted Trees (GBT)                    |
+-----------------------------------+-----------------------------------+
                                    |
                 +------------------+------------------+
                 v                                     v
+---------------------------------+   +---------------------------------+
|   Serialized Models & Artifacts |   |  Streamlit + Plotly Dashboard   |
|  models/ & artifacts/ (KPIs,    |   |  Executive KPIs, SQL EDA, ROC & |
|  curves, EDA tables, schema)    |   |  PR curves, live CSV scoring    |
+---------------------------------+   +---------------------------------+
```

### Core Engineering Pillars
* **Cluster Optimization:** Configures `SparkSession` with Adaptive Query Execution (`AQE`), partition coalescing, and skew join handling for scalable execution.
* **Hybrid RDD & Spark SQL Processing:** Combines low level MapReduce `RDD` operations (`map`, `filter`, `reduceByKey`, `reduce`) with `Spark SQL` queries and `Window` partitions (`ProductCD` and `card1`) to capture peer spend ratios and transaction velocity.
* **Modular Spark ML Benchmarking:** Structures end to end `VectorAssembler -> StandardScaler -> Classifier` stages across **Class Weighted Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosted Trees (GBT)**.
* **Interactive Risk Dashboard:** Delivers KPI cards, `Spark SQL` exploratory filters, **ROC AUC** and **PR AUC** comparisons, **F1 Score** and threshold sensitivity views, and batch CSV scoring via `app.py`.

---

## Pipelines and Analytical Outputs

All training runs, `Spark SQL` summary tables, evaluation metrics, and plots are generated from `digital_payment_fraud_intelligence.ipynb` and exported into `models/` and `artifacts/` for visualization in `app.py`.

### 1. Exploratory Data Analysis & Spark SQL Outputs
* Fraud rate and class imbalance breakdown across payment records and identity joins
* `ProductCD` and `card1` window aggregations highlighting high risk transaction segments and spend deviations
* Exported EDA tables and KPI metadata stored in `artifacts/`

### 2. Model Benchmarking & Evaluation Metrics
Models are trained and compared inside modular **Spark ML** pipelines using **PR AUC**, **ROC AUC**, **F1 Score**, and threshold sensitivity analysis tailored to imbalanced fraud detection:

| Model | Pipeline Stage | Primary Evaluation Metrics | Status |
| :--- | :--- | :--- | :--- |
| Class Weighted Logistic Regression | `VectorAssembler` -> `StandardScaler` -> `LogisticRegression` | PR AUC, ROC AUC, F1 Score, Threshold Analysis | Ready in Notebook |
| Decision Tree | `VectorAssembler` -> `StandardScaler` -> `DecisionTreeClassifier` | PR AUC, ROC AUC, F1 Score, Threshold Analysis | Ready in Notebook |
| Random Forest | `VectorAssembler` -> `StandardScaler` -> `RandomForestClassifier` | PR AUC, ROC AUC, F1 Score, Threshold Analysis | Ready in Notebook |
| Gradient Boosted Trees (GBT) | `VectorAssembler` -> `StandardScaler` -> `GBTClassifier` | PR AUC, ROC AUC, F1 Score, Threshold Analysis | Ready in Notebook |

### 3. Visual Outputs & Interactive Risk Scoring
* **ROC & Precision Recall Curves:** Side by side model discrimination and minority class precision recall trade offs exported to `artifacts/` and rendered in `app.py`.
* **Threshold Sensitivity Analysis:** Decision threshold tuning to balance fraud recall against false positive alert volume.
* **Live Batch Scoring (`app.py`):** Upload or test with `sample_transactions.csv` to inspect predicted risk scores and segmented outputs interactively.

---

## Repository Structure

```text
digital-payment-fraud-intelligence/
├── digital_payment_fraud_intelligence.ipynb  # End to end PySpark Big Data & Spark ML notebook
├── app.py                                    # Interactive Streamlit & Plotly risk analytics app
├── requirements.txt                          # Python dependencies for Spark, ML & dashboarding
├── sample_transactions.csv                   # 50 row sample file for instant batch risk scoring
├── models/                                   # Serialized Spark PipelineModels & feature schema
└── artifacts/                                # Exported Spark SQL EDA tables, metrics & plots
```

---

## How to Run

### 1. Clone the Repository

```bash
git clone [https://github.com/joseph-akram/digital-payment-fraud-intelligence.git](https://github.com/joseph-akram/digital-payment-fraud-intelligence.git)
cd digital-payment-fraud-intelligence
```

### 2. Create a Virtual Environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train Models & Export Artifacts

1. Add your `KAGGLE_API_TOKEN` to Google Colab Secrets or your local environment variables.
2. Open `digital_payment_fraud_intelligence.ipynb` (in Google Colab or Jupyter) and run all cells to download the IEEE CIS dataset, execute the `RDD`, `Spark SQL`, and `Spark ML` pipelines, and populate `models/` and `artifacts/`.

### 5. Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

---

## Key Engineering Takeaways

* Built scalable distributed data transformations using `PySpark` `RDD` APIs, `Spark SQL`, and `Window` functions
* Addressed severe fraud class imbalance using class weighting and threshold sensitive evaluation (`PR AUC`, `ROC AUC`, `F1 Score`)
* Structured reproducible `Spark ML` pipelines (`VectorAssembler` -> `StandardScaler` -> `Classifier`) with serialized models and artifacts
* Connected offline model training and `Spark SQL` analytics to an interactive `Streamlit` and `Plotly` scoring interface

---

## Author

**Joseph Akram**

Computer Science Undergraduate (AI Major) | Data & AI Engineering

[![GitHub](https://img.shields.io/badge/GitHub-joseph--akram-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/joseph-akram)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Joseph_Akram-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/josephakram/)

---

## License

This project is licensed under the **MIT License**.

Copyright (c) 2026 Joseph Akram

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
