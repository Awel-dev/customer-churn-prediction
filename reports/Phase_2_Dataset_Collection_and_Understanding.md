# Phase 2 — Dataset Collection and Understanding

## 2.1 Dataset Selection

For this project, we selected the **Telco Customer Churn Dataset** from Kaggle. We considered two available datasets and selected the BlastChar version because it is a widely used version of the IBM Telco Customer Churn sample dataset.

**Dataset source:**  
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset contains historical customer information from a fictional telecommunications company. It provides demographic, account, service, and financial information that can be used to study customer churn.

The dataset was downloaded as a ZIP file, extracted, and stored in the project's `data/raw/` directory.

**Dataset file:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

## 2.2 Loading the Dataset

We used Python and the Pandas library to load the CSV file into a DataFrame.

```python
import pandas as pd

file_path = "../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
```

The dataset was loaded successfully. We used `df.head()` and `df.tail()` to inspect the first and last records and confirm that the data was loaded correctly.

## 2.3 Dataset Overview

We used `df.shape` to identify the number of records and columns.

The dataset contains:

- **Total records:** 7,043 customers
- **Total columns:** 21
- **Customer identifier:** 1 column (`customerID`)
- **Potential input features:** 19 columns
- **Target variable:** 1 column (`Churn`)

Each row represents one customer, while each column contains a particular attribute or outcome associated with that customer.

## 2.4 Dataset Features and Their Descriptions

The dataset contains the following 21 columns:

| Column | Description |
|---|---|
| customerID | Unique identifier assigned to each customer |
| gender | Customer's gender |
| SeniorCitizen | Indicates whether the customer is a senior citizen (0 or 1) |
| Partner | Indicates whether the customer has a partner |
| Dependents | Indicates whether the customer has dependents |
| tenure | Number of months the customer has stayed with the company |
| PhoneService | Indicates whether the customer has phone service |
| MultipleLines | Indicates whether the customer has multiple phone lines |
| InternetService | Type of internet service used by the customer |
| OnlineSecurity | Indicates whether online security service is included |
| OnlineBackup | Indicates whether online backup service is included |
| DeviceProtection | Indicates whether device protection service is included |
| TechSupport | Indicates whether technical support is included |
| StreamingTV | Indicates whether streaming TV service is included |
| StreamingMovies | Indicates whether streaming movie service is included |
| Contract | Type of customer contract |
| PaperlessBilling | Indicates whether paperless billing is enabled |
| PaymentMethod | Payment method used by the customer |
| MonthlyCharges | Monthly amount charged to the customer |
| TotalCharges | Total accumulated charges for the customer |
| Churn | Indicates whether the customer left the company |

For easier understanding, the features can be grouped into the following categories:

1. **Demographic features:** gender, SeniorCitizen, Partner, and Dependents.
2. **Account features:** tenure, Contract, PaperlessBilling, and PaymentMethod.
3. **Service features:** PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, and StreamingMovies.
4. **Financial features:** MonthlyCharges and TotalCharges.
5. **Customer identifier:** customerID.
6. **Target variable:** Churn.

The `customerID` column is an identifier rather than a meaningful predictive feature. Therefore, it will be excluded from the model's input features during preprocessing.

## 2.5 Data Types

We used `df.info()` to inspect the data types of the columns.

The results showed:

| Data type | Number of columns |
|---|---:|
| String (`str`) | 18 |
| Integer (`int64`) | 2 |
| Float (`float64`) | 1 |
| **Total** | **21** |

Most columns contain categorical information stored as strings. The numerical columns include `SeniorCitizen`, `tenure`, and `MonthlyCharges`.

An important observation was that `TotalCharges` is stored as a string even though it represents numerical monetary values. This is caused by invalid or blank entries in the column and will be addressed during data preprocessing.

## 2.6 Descriptive Statistics

We used `df.describe()` to examine the numerical columns and understand their distributions.

The main findings were:

| Statistic | SeniorCitizen | tenure | MonthlyCharges |
|---|---:|---:|---:|
| Count | 7,043 | 7,043 | 7,043 |
| Mean | 0.162 | 32.37 | 64.76 |
| Standard deviation | 0.369 | 24.56 | 30.09 |
| Minimum | 0 | 0 | 18.25 |
| Median | 0 | 29 | 70.35 |
| Maximum | 1 | 72 | 118.75 |

From these statistics, we observed that:

- Approximately 16.2% of the records have `SeniorCitizen = 1`.
- The average customer tenure is approximately 32.37 months.
- The median customer tenure is 29 months.
- Monthly charges have an average of approximately 64.76.

We also examined categorical statistics using `df.describe(include="str")`. This helped us identify the number of unique categories and the most frequent values in categorical columns.

For example, the most frequent contract type is `Month-to-month`, and the most frequent payment method is `Electronic check`.

## 2.7 Target Variable Identification

The target variable for this project is **Churn**.

It represents whether a customer discontinued the company's services.

The target contains two possible values:

- **Yes:** The customer left the company.
- **No:** The customer remained with the company.

This makes our project a **supervised binary classification problem**.

The input features (X) consist of relevant customer information, while the target (y) is the `Churn` column.

The model will learn patterns from historical customer records and use them to predict whether a customer is likely to churn or remain.

### Target Distribution

We used `df["Churn"].value_counts()` to examine the distribution of the target variable.

| Churn status | Number of customers | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |
| **Total** | **7,043** | **100%** |

The results show that approximately 73.46% of customers stayed with the company, while 26.54% discontinued its services.

This indicates that the dataset has a **class imbalance**, because the number of customers who stayed is considerably higher than the number who churned.

This observation is important when selecting evaluation metrics. We should not depend on accuracy alone; precision, recall, F1-score, and the confusion matrix will also be used during model evaluation.

## 2.8 Data Quality Inspection

We performed several checks to identify missing values, blank entries, and duplicate records.

### A. Missing Values

We used:

```python
df.isnull().sum()
```

The result showed zero recognized missing values in all columns.

However, this did not mean that the dataset contained no invalid or blank entries.

### B. Blank Values in TotalCharges

We investigated the `TotalCharges` column using:

```python
(df["TotalCharges"].str.strip() == "").sum()
```

The result was **11 blank values**.

Further inspection showed that all 11 records had:

- `tenure = 0`
- `Churn = No`
- Valid `MonthlyCharges` values

These records may represent customers who have recently joined and have not accumulated charges yet. However, this is an interpretation rather than a confirmed explanation from the dataset provider.

The blank values will be handled during the preprocessing phase.

### C. Duplicate Records

We used:

```python
df.duplicated().sum()
```

The result was zero, indicating that no completely duplicated rows (including `customerID`) were identified.

Checking duplicates **excluding `customerID`** (`df.drop(columns=["customerID"]).duplicated().sum()`) reveals **22** rows with identical feature and target values. Because each row has a unique `customerID`, these records were retained as distinct customer accounts rather than dropped.

### D. Customer ID Uniqueness

We checked the number of unique customer IDs using:

```python
df["customerID"].nunique()
```

The result was 7,043, which matches the total number of records.

Therefore, every customer record has a unique identifier.

## 2.9 Dataset Limitations and Assumptions

Although the selected dataset is suitable for our academic project, it has some limitations.

1. **Industry limitation:** The dataset represents a telecommunications company and may not represent customer behavior in other industries.
2. **Fictional company:** The dataset is associated with a fictional company, so its patterns may differ from those of actual businesses.
3. **Historical data:** The model learns from historical customer information, and customer behavior may change over time.
4. **Blank values:** The 11 blank entries in `TotalCharges` require appropriate treatment during preprocessing.
5. **Class imbalance:** The number of customers who churned is smaller than the number who stayed.
6. **Limited generalization:** A model trained on this dataset cannot automatically be assumed to work accurately for Ethiopian businesses or other industries without suitable data and further validation.

We also make the following assumptions:

- Each row represents one customer.
- The `Churn` column represents the historical customer outcome.
- Customer demographic, account, service, and financial information may contain useful patterns for predicting churn.
- Historical patterns can help estimate the churn likelihood of customers with similar characteristics.

## 2.10 Ethical Considerations

The project should consider the following ethical issues:

- **Privacy:** Customer information should be handled responsibly and should not be unnecessarily exposed.
- **Fairness:** Features such as gender and SeniorCitizen may introduce differences in model predictions across customer groups. These differences should be considered when evaluating the model.
- **Responsible predictions:** Model predictions represent estimates, not guaranteed future outcomes.
- **Human oversight:** Predictions should support business decisions rather than automatically penalize or disadvantage customers.

## 2.11 Phase 2 Conclusion

In this phase, we successfully selected, downloaded, loaded, and inspected the Telco Customer Churn dataset.

The dataset contains 7,043 customer records and 21 columns, including 19 potential input features, one customer identifier, and one target variable.

We identified `Churn` as the target variable and established that the project is a supervised binary classification problem. We also discovered 11 whitespace-only entries in `TotalCharges`, found no completely duplicated rows, and confirmed that all customer IDs are unique.

The target distribution revealed that 26.54% of customers churned and 73.46% remained, indicating class imbalance.

These findings provide the necessary understanding of the dataset before proceeding to exploratory data analysis and data preprocessing.

**Phase 2 is complete.** The next phase will focus on Exploratory Data Analysis (EDA) to discover patterns, relationships, and trends within the dataset.