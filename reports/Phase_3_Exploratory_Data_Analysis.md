# Phase 3 — Exploratory Data Analysis (EDA)

## Project: Customer Churn Prediction System

### 1. Objective

The objective of this phase was to explore the Telco Customer Churn dataset, understand the distributions of its features, investigate relationships between customer characteristics and churn, and identify patterns that may help predict customer churn.

### 2. Dataset Overview

The dataset contains 7,043 customer records and 21 columns.

- 19 potential input features
- 1 customer identifier (`customerID`)
- 1 target variable (`Churn`)

The target variable contains two classes:

| Churn status | Customers | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |
| **Total** | **7,043** | **100%** |

The dataset is imbalanced because the number of customers who stayed is considerably higher than the number who churned.

### 3. Numerical Feature Analysis

Histograms and descriptive statistics were used to understand the distributions of numerical features.

The main observations were:

- **Tenure:** Customers are distributed across the full range of 0–72 months, with concentrations among newer customers and customers with longer relationships.
- **MonthlyCharges:** Charges vary considerably, with customers distributed across lower and higher monthly charge ranges.
- **TotalCharges:** The distribution is positively skewed (right-skewed), with many lower accumulated charges and fewer high accumulated charges.

Boxplots were also used to investigate potential outliers.

No visible outliers were detected using the 1.5 × IQR boxplot rule. Therefore, no observations will be removed based on these boxplots alone.

### 4. Categorical Feature Analysis

Frequency tables and bar charts were used to examine categorical feature distributions.

Important observations included:

- Gender and Partner have relatively balanced distributions.
- Most customers do not have dependents.
- Most customers use PhoneService.
- Fiber optic is the most common internet service.
- Many customers do not subscribe to OnlineSecurity or TechSupport.
- Month-to-month is the most common contract type.
- Most customers use paperless billing.
- Electronic check is the most common payment method.

The category "No internet service" represents a valid customer category, not missing data.

### 5. Categorical Features and Churn

Percentage comparisons were used to investigate relationships between categorical features and churn.

Important findings:

| Feature | Category | Churn rate |
|---|---|---:|
| Contract | Month-to-month | 42.71% |
| Contract | One year | 11.27% |
| Contract | Two year | 2.83% |
| InternetService | Fiber optic | 41.89% |
| InternetService | DSL | 18.96% |
| PaymentMethod | Electronic check | 45.29% |
| PaymentMethod | Bank transfer automatic | 16.71% |
| TechSupport | No | 41.64% |
| TechSupport | Yes | 15.17% |
| OnlineSecurity | No | 41.77% |
| OnlineSecurity | Yes | 14.61% |
| PaperlessBilling | Yes | 33.57% |
| PaperlessBilling | No | 16.33% |
| SeniorCitizen | 1 | 41.68% |
| SeniorCitizen | 0 | 23.61% |

Gender showed only a small difference in churn rates:

- Female: 26.92%
- Male: 26.16%

These observations suggest that contract type, internet service, payment method, and additional support services may be useful features for predicting churn.

These are associations in the dataset, not proof of causation.

### 6. Numerical Features and Churn

Numerical features were compared between customers who stayed and customers who churned.

| Feature | Stayed (No) — Mean | Churned (Yes) — Mean |
|---|---:|---:|
| Tenure | 37.57 | 17.98 |
| MonthlyCharges | 61.27 | 74.44 |
| TotalCharges | 2,555.34 | 1,531.80 |

Important observations:

- Customers who churned had substantially shorter average tenure.
- Customers who churned had higher average monthly charges.
- Customers who churned had lower average total charges, partly explained by their shorter tenure.

Tenure appears to be an important numerical feature for understanding customer churn.

### 7. Numerical Correlation Analysis

Pearson correlation analysis was used to examine linear relationships among numerical features and the encoded churn target.

| Feature relationship | Correlation |
|---|---:|
| Tenure and Churn | -0.35 |
| MonthlyCharges and Churn | 0.19 |
| TotalCharges and Churn | -0.20 |
| SeniorCitizen and Churn | 0.15 |
| Tenure and TotalCharges | 0.83 |
| MonthlyCharges and TotalCharges | 0.65 |

Important observations:

- Tenure has the strongest linear correlation with churn among the numerical features examined.
- Tenure and TotalCharges have a strong positive relationship.
- MonthlyCharges and TotalCharges have a moderately strong positive relationship.
- The other numerical features have relatively weak linear correlations with churn.

Correlation does not establish causation and does not capture every possible relationship.

### 8. Data Quality Observations

During the analysis, the following data quality issues were identified:

1. `TotalCharges` was initially stored as a text column instead of a numerical column.
2. After converting `TotalCharges` to numeric, 11 missing values were identified.
3. The 11 missing values correspond to customers with zero tenure.
4. No full duplicate customer records (including `customerID`) were identified; however, **22** rows share identical feature and target values when `customerID` is excluded. Because each row has a unique identifier, all 7,043 records were retained for preprocessing.
5. All 7,043 customer identifiers were unique.
6. `customerID` is an identifier and should not be used as a predictive feature.
7. `SeniorCitizen` is semantically a binary category (`0`/`1`), stored as `int64`, and is included in `numerical_features` during preprocessing for consistency with the baseline pipelines.

These observations will guide the preprocessing phase.

### 9. Key Findings

The EDA produced several important findings:

1. The target variable is imbalanced, with 26.54% churned customers and 73.46% customers who stayed.
2. Customers with month-to-month contracts have a substantially higher churn rate than customers with longer contracts.
3. Customers using electronic check have a higher churn rate than customers using automatic payment methods.
4. Customers without OnlineSecurity or TechSupport have higher churn rates than customers with these services.
5. Customers who churned generally have shorter tenure.
6. Customers who churned have higher average monthly charges.
7. Tenure has the strongest numerical linear correlation with churn among the numerical features examined.

### 10. Conclusion

Exploratory Data Analysis revealed meaningful patterns in customer characteristics and churn behavior.

Contract type, payment method, support services, tenure, and monthly charges appear to be useful features for the Customer Churn Prediction System.

The analysis also identified preprocessing requirements, including converting `TotalCharges` to numeric, handling its 11 missing values, excluding the customer identifier, and preparing categorical and numerical features for machine learning.

These findings will guide the next phase: Data Preprocessing.

**Important limitation:** The dataset represents a fictional telecommunications company. The observed patterns should not be assumed to apply to every telecommunications business or to customers in Ethiopia without further validation.