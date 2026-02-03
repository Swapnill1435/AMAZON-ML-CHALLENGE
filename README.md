# 🛒 Amazon Product Price Prediction using Machine Learning

## 📌 Overview
This project implements a **memory-efficient machine learning pipeline** to predict **Amazon product prices** using product catalog text data.  
Since the dataset is large, the entire pipeline is optimized to run on **Google Colab with limited RAM** using:
- Chunk-wise processing
- Sparse matrices
- Google Drive storage

The solution combines **text-based features**, **custom feature engineering**, and **LightGBM regression** to generate price predictions.

---

## 🎯 Problem Statement
Given Amazon product catalog text, predict the **product price** as accurately as possible using machine learning while efficiently handling large-scale data.

---

## 🎯 Objectives
- Convert unstructured product text into numerical features
- Handle large datasets without memory overflow
- Engineer meaningful features from text
- Train a scalable regression model
- Evaluate model performance using an appropriate metric
- Generate predictions for unseen test data

---

## 🧠 Concepts & Techniques Used
- TF-IDF Vectorization
- Regex-based Feature Engineering
- Sparse Matrix Operations
- Chunk-wise Data Processing
- Log Transformation
- Gradient Boosting (LightGBM)
- SMAPE Evaluation Metric
- Memory Optimization (Garbage Collection)

---

## 📊 Dataset Description
### Files Used
- `train.csv` – Contains product text and prices
- `test.csv` – Contains product text only

### Important Columns
- `catalog_content` → Product title + description (text feature)
- `price` → Target variable (training data only)
- `id` → Unique product identifier

---

## ⚙️ Complete Workflow Explanation

### 1️⃣ Google Drive Integration
Google Drive is mounted in Google Colab to:
- Store processed feature chunks
- Save trained vectorizer
- Avoid recomputation
- Prevent RAM overflow

---

### 2️⃣ Libraries Used
- `pandas`, `numpy` → Data handling
- `scikit-learn` → TF-IDF, train-test split
- `lightgbm` → Regression model
- `scipy.sparse` → Sparse feature matrices
- `pickle` → Save vectorizer
- `gc` → Manual memory cleanup

---

### 3️⃣ TF-IDF Vectorization
TF-IDF converts text into numerical form:

```python
TfidfVectorizer(
    stop_words='english',
    max_features=20000,
    ngram_range=(1, 2)
)
---

### 4️⃣ IPQ (Item Pack Quantity) Feature Engineering

A custom regex-based function extracts numeric quantity information from product text.

**Examples detected:**
- `pack of 4`
- `2 count`
- `set of 6`
- `3 x 500ml`

If no quantity is detected, the default value is **1**.

📌 **Why IPQ matters:**  
Product quantity directly impacts price, and this numeric signal improves prediction accuracy.

---

### 5️⃣ Chunk-Wise Data Processing

To efficiently process large datasets:

- CSV files are read in chunks of **10,000 rows**
- For each chunk:
  - IPQ feature is generated
  - TF-IDF transformation is applied
  - Text and numeric features are combined
  - Data is saved as sparse matrices on disk
  - RAM is cleared using garbage collection

This approach prevents Google Colab session crashes due to memory overflow.

---

### 6️⃣ Target Variable Transformation

The price is log-transformed before training:

```python
y = log1p(price)


📌 Why log transformation?

Reduces skewness

Stabilizes variance

Improves regression learning

Predictions are converted back using:

expm1(predictions)

7️⃣ Combining Processed Chunks

All saved chunks are:

Loaded from disk

Combined using sparse matrix stacking

Target values concatenated

This forms the final training dataset with high-dimensional sparse features.

8️⃣ Train–Validation Split

The dataset is split into:

80% training

20% validation

A fixed random seed ensures reproducibility.

9️⃣ Model Training (LightGBM)

The regression model used is LightGBM Regressor.

Key parameters:

Objective: regression_l1

Metric: rmse

Learning rate: 0.05

Number of estimators: 2000

Feature and row subsampling enabled

📌 Why LightGBM?

Efficient with sparse data

Fast training

Scales well for large datasets

🔟 Model Evaluation – SMAPE
What is SMAPE?

SMAPE (Symmetric Mean Absolute Percentage Error) measures prediction accuracy as a percentage while treating over- and under-predictions equally.

SMAPE Formula

Why SMAPE is Used?

Scale-independent

Works well for price prediction

Penalizes relative error fairly

Result
Validation SMAPE ≈ 51.5%

1️⃣1️⃣ Test Prediction & Output Generation

Model predicts prices for test data (log scale)

Predictions are converted back to original price scale

Output is saved as:

test_out.csv


Format:

id	prediction
📈 Results

Successfully trained a price prediction model

Efficient handling of large text data

Predictions generated without memory overflow

End-to-end ML pipeline executed in Google Colab

⚠️ Limitations

Accuracy depends on text quality

Regex-based IPQ extraction may miss complex cases

SMAPE can be improved with richer features

🚀 Future Scope

Use word embeddings or transformer models (BERT)

Add structured metadata (brand, category)

Hyperparameter tuning

Model deployment as a web application
