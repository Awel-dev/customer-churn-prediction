# Phase 4: Data Preprocessing

## 1. Introduction

Data preprocessing is an important stage in machine learning. Real-world datasets may contain missing values, incorrect data types, duplicate records, inconsistent values, or features that cannot be directly used by machine learning algorithms.

The purpose of this phase was to prepare the Telco Customer Churn dataset for machine learning model development.

The preprocessing activities included:

1. Loading and inspecting the dataset.
2. Cleaning and validating the data.
3. Identifying and handling missing values.
4. Investigating potential outliers.
5. Separating input features and the target variable.
6. Splitting the dataset into training and testing sets.
7. Encoding categorical features.
8. Scaling numerical features.
9. Combining the processed features.

The main objective was to produce clean, numerical, and properly structured data that could be used to train and evaluate classification models.

## 2. Dataset Loading

The original dataset was loaded from the raw data directory.

**Dataset location:**

`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The Pandas library was used to load the CSV file.

```python
import pandas as pd

file_path = "../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

processed_df = df.copy()
```

A copy of the original DataFrame was created to preserve the original dataset while performing preprocessing operations on `processed_df`.

### 2.1 Initial Dataset Information

The dataset contained:

| Description                               | Value |
| ----------------------------------------- | ----: |
| Total records                             | 7,043 |
| Total columns                             |    21 |
| Input features before removing identifier |    20 |
| Target variable                           |     1 |
| Numerical features after conversion       |     4 |
| Categorical features                      |    15 |

The dataset contains customer demographic information, account information, subscribed services, financial information, and the target variable `Churn`.

## 3. Data Cleaning and Validation

The first cleaning activity was to check the dataset for duplicate records, unique customer identifiers, missing values, and invalid numerical values.

### 3.1 Checking Duplicate Records

Duplicate records can negatively affect model training because the same observation may be counted more than once.

The following code was used:

```python
duplicate_count = processed_df.duplicated().sum()

print("Duplicate records:", duplicate_count)
```

**Result:**

| Check             | Result |
| ----------------- | -----: |
| Duplicate records |      0 |

There were no full duplicate records (including `customerID`) in the dataset. Checking duplicates **excluding `customerID`** reveals **22** rows with identical feature and target values. Because every record has a unique `customerID`, these rows were retained as distinct customer accounts rather than dropped.

### 3.2 Checking Customer Identifiers

The `customerID` column was checked to confirm whether customer identifiers were unique.

```python
unique_ids = processed_df["customerID"].nunique()

print("Unique customer IDs:", unique_ids)
```

**Result:**

- Total records: 7,043
- Unique customer IDs: 7,043

Every customer had a unique identifier.

### 3.3 Checking Missing Values

The initial missing-value inspection was performed using:

```python
processed_df.isnull().sum()
```

The initial inspection reported zero missing values in all columns.

However, further investigation revealed that the `TotalCharges` column contained 11 blank or whitespace-only values.

These values were not initially recognized as missing because they were stored as text rather than actual numerical missing values.

### 3.4 Checking Numerical Values

The numerical columns were inspected to identify negative values and unusual ranges.

| Feature        | Minimum | Maximum | Negative values |
| -------------- | ------: | ------: | --------------: |
| SeniorCitizen  |       0 |       1 |               0 |
| tenure         |       0 |      72 |               0 |
| MonthlyCharges |   18.25 |  118.75 |               0 |

No invalid negative values were found.

The `SeniorCitizen` feature was represented using binary values:

- 0: Not a senior citizen.
- 1: Senior citizen.

No records were removed during data cleaning.

## 4. Handling Missing Values

### 4.1 Identifying the Missing Values

The `TotalCharges` column was initially stored as a string data type.

To identify the blank values correctly, whitespace was removed and the column was converted into a numerical data type.

```python
processed_df["TotalCharges"] = pd.to_numeric(
    processed_df["TotalCharges"].str.strip(),
    errors="coerce"
)
```

The `errors="coerce"` parameter converts values that cannot be interpreted as numbers into `NaN` (Not a Number).

After conversion, the missing-value inspection showed:

| Feature            | Missing values |
| ------------------ | -------------: |
| TotalCharges       |             11 |
| All other features |              0 |

### 4.2 Investigating Missing Records

The 11 records with missing `TotalCharges` values were investigated.

The investigation showed that:

- All 11 customers had a tenure of 0 months.
- All 11 customers had a churn value of `No`.

These observations suggested that the customers were new customers who had not accumulated total charges.

### 4.3 Handling the Missing Values

The missing `TotalCharges` values were replaced with 0.

```python
processed_df["TotalCharges"] = processed_df["TotalCharges"].fillna(0)
```

**Reason for this decision:**

Since all 11 affected customers had a tenure of zero, assigning zero was a reasonable representation of their accumulated charges in this dataset.

After replacement, the missing-value inspection confirmed that there were no remaining missing values.

| Description                    | Result |
| ------------------------------ | -----: |
| Missing values before handling |     11 |
| Missing values after handling  |      0 |
| Records removed                |      0 |

All 7,043 records were retained.

## 5. Outlier Investigation

Outliers are observations that are unusually far from the general distribution of a feature.

They may represent unusual customer behavior, extreme values, or possible data errors.

The Interquartile Range (IQR) method was used to investigate potential outliers in the numerical features.

### 5.1 IQR Method

The Interquartile Range is calculated using:

\[
IQR = Q3 - Q1
\]

Where:

- Q1 represents the first quartile (25th percentile).
- Q3 represents the third quartile (75th percentile).

The lower and upper boundaries are calculated as:

\[
Lower = Q1 - 1.5(IQR)
\]

\[
Upper = Q3 + 1.5(IQR)
\]

Any observation below the lower boundary or above the upper boundary is identified as a potential outlier.

### 5.2 Outlier Investigation Results

The following results were obtained:

| Feature        |     Q1 |      Q3 |     IQR | Lower boundary | Upper boundary | Potential outliers |
| -------------- | -----: | ------: | ------: | -------------: | -------------: | -----------------: |
| tenure         |   9.00 |   55.00 |   46.00 |         -60.00 |         124.00 |                  0 |
| MonthlyCharges |  35.50 |   89.85 |   54.35 |        -46.025 |        171.375 |                  0 |
| TotalCharges   | 398.55 | 3786.60 | 3388.05 |      -4683.525 |       8868.675 |                  0 |

### 5.3 Outlier Handling Decision

The investigation identified no potential outliers in the three numerical features examined using the IQR method.

Therefore:

- No outlier records were removed.
- No numerical values were capped or transformed because of outlier detection.
- All 7,043 records were retained.

This decision preserved the original customer observations.

The IQR investigation does not prove that every value is error-free; it indicates that no observations crossed the calculated IQR boundaries.

## 6. Separating Input Features and Target Variable

Before training machine learning models, the input features and target variable must be separated.

### 6.1 Removing the Customer Identifier

The `customerID` column was removed from the input features.

Although it uniquely identifies each customer, it does not provide meaningful customer behavior information for predicting churn.

Keeping it as a predictive feature could cause the model to learn irrelevant patterns.

### 6.2 Defining Input Features and Target

The input features were assigned to `X`, while the target variable was assigned to `y`.

```python
X = processed_df.drop(
    columns=["customerID", "Churn"]
)

y = processed_df["Churn"].map({
    "No": 0,
    "Yes": 1
})
```

The target variable was converted into binary numerical values:

| Original value | Encoded value |
| -------------- | ------------: |
| No             |             0 |
| Yes            |             1 |

This conversion allows classification algorithms to work with the target variable.

### 6.3 Result

| Variable            | Shape      |
| ------------------- | ---------- |
| X (input features)  | (7043, 19) |
| y (target variable) | (7043,)    |

The target distribution was:

| Churn class | Number of customers |
| ----------- | ------------------: |
| No (0)      |               5,174 |
| Yes (1)     |               1,869 |
| **Total**   |           **7,043** |

The dataset contains approximately 73.46% non-churn customers and 26.54% churn customers.

This indicates class imbalance, meaning that the number of customers who did not churn is considerably higher than the number who churned.

This observation will be considered during model development and evaluation.

## 7. Splitting the Dataset

The dataset was divided into training and testing sets.

- **Training set:** Used to train machine learning models.
- **Testing set:** Used to evaluate how well the trained models perform on unseen observations.

An 80:20 split was selected.

### 7.1 Stratified Train-Test Split

The `train_test_split` function from Scikit-learn was used.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

The `stratify=y` parameter preserves approximately the same target-class proportions in both datasets.

The `random_state=42` parameter makes the split reproducible.

### 7.2 Training and Testing Results

| Dataset      | Number of records | Percentage |
| ------------ | ----------------: | ---------: |
| Training set |             5,634 |        80% |
| Testing set  |             1,409 |        20% |
| **Total**    |         **7,043** |   **100%** |

The resulting shapes were:

| Variable | Shape      |
| -------- | ---------- |
| X_train  | (5634, 19) |
| X_test   | (1409, 19) |
| y_train  | (5634,)    |
| y_test   | (1409,)    |

### 7.3 Target Distribution After Splitting

The training set contained:

| Churn class | Number of customers | Percentage |
| ----------- | ------------------: | ---------: |
| No (0)      |               4,139 |     73.46% |
| Yes (1)     |               1,495 |     26.54% |

The testing set contained:

| Churn class | Number of customers | Percentage |
| ----------- | ------------------: | ---------: |
| No (0)      |               1,035 |     73.46% |
| Yes (1)     |                 374 |     26.54% |

The target distribution remained approximately the same in both sets.

Therefore, stratification was successful.

## 8. Encoding Categorical Features

Machine learning algorithms generally require numerical input rather than raw text categories.

For example, values such as `Male`, `Female`, `Month-to-month`, and `Two year` cannot be directly used by most numerical machine learning algorithms.

One-Hot Encoding was selected to convert categorical features into numerical representations.

### 8.1 Identifying Numerical and Categorical Features

The input features were separated into numerical and categorical groups.

**Numerical features:**

```python
numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]
```

There were four numerical features. *(Note: `SeniorCitizen` is semantically a binary categorical indicator stored as `0`/`1`, and is grouped with `numerical_features` here so it passes through the baseline scaling pipeline consistently.)*

**Categorical features:**

```python
categorical_features = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]
```

There were 15 categorical features.

### 8.2 Applying One-Hot Encoding

The `OneHotEncoder` class from Scikit-learn was used.

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

X_train_encoded = encoder.fit_transform(
    X_train[categorical_features]
)

X_test_encoded = encoder.transform(
    X_test[categorical_features]
)
```

The encoder was fitted using only the training data.

The testing data was transformed using the already fitted encoder.

This is important because the test set must not be used to learn preprocessing parameters or categories.

### 8.3 Understanding One-Hot Encoding

For example, the `Contract` feature contains three categories:

- Month-to-month
- One year
- Two year

One-Hot Encoding represents these categories using separate binary columns.

| Contract       | Contract_Month-to-month | Contract_One year | Contract_Two year |
| -------------- | ----------------------: | ----------------: | ----------------: |
| Month-to-month |                       1 |                 0 |                 0 |
| One year       |                       0 |                 1 |                 0 |
| Two year       |                       0 |                 0 |                 1 |

Each customer receives a numerical representation of their category.

The `handle_unknown="ignore"` parameter allows the encoder to handle categories that were not present when it was fitted.

### 8.4 Encoding Results

| Description                   |     Result |
| ----------------------------- | ---------: |
| Original categorical features |         15 |
| Encoded categorical columns   |         41 |
| Encoded training shape        | (5634, 41) |
| Encoded testing shape         | (1409, 41) |

The 15 categorical features were transformed into 41 numerical columns.

The encoded values were also inspected using a Pandas DataFrame to verify that the conversion was successful.

## 9. Scaling Numerical Features

Numerical features can have very different value ranges.

For example:

- `SeniorCitizen` ranges from 0 to 1.
- `tenure` ranges from 0 to 72.
- `MonthlyCharges` ranges from 18.25 to 118.75.
- `TotalCharges` has a much larger numerical range.

Features with larger numerical values may have a stronger influence on algorithms that are sensitive to feature scale.

To address this issue, StandardScaler was used.

### 9.1 Standardization

Standardization transforms numerical values so that they have approximately:

- Mean = 0
- Standard deviation = 1

The mathematical formula is:

\[
z = \frac{x-\mu}{\sigma}
\]

Where:

- \(x\) is the original value.
- \(\mu\) is the mean of the training feature.
- \(\sigma\) is the standard deviation of the training feature.
- \(z\) is the standardized value.

### 9.2 Applying StandardScaler

The `StandardScaler` class was imported from Scikit-learn.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train[numerical_features]
)

X_test_scaled = scaler.transform(
    X_test[numerical_features]
)
```

The scaler was fitted using the training data only.

The same learned mean and standard deviation were then used to transform the testing data.

This prevents information from the testing set from influencing the scaling process.

### 9.3 Scaling Results

The training data was inspected using descriptive statistics after scaling.

| Statistic          | SeniorCitizen | tenure | MonthlyCharges | TotalCharges |
| ------------------ | ------------: | -----: | -------------: | -----------: |
| Count              |          5634 |   5634 |           5634 |         5634 |
| Mean               |         0.000 | -0.000 |         -0.000 |        0.000 |
| Standard deviation |         1.000 |  1.000 |          1.000 |        1.000 |
| Minimum            |        -0.442 | -1.322 |         -1.544 |       -1.009 |
| 25%                |        -0.442 | -0.956 |         -0.971 |       -0.832 |
| 50%                |        -0.442 | -0.142 |          0.185 |       -0.397 |
| 75%                |        -0.442 |  0.916 |          0.832 |        0.674 |
| Maximum            |         2.264 |  1.608 |          1.786 |        2.802 |

The results confirmed that the numerical features were standardized successfully.

Small differences around zero are due to rounding.

## 10. Combining Processed Features

After encoding categorical features and scaling numerical features, the two groups needed to be combined into one processed feature matrix.

The training and testing sets had the following transformed features:

- Four scaled numerical features.
- Forty-one encoded categorical features.

Therefore, each customer had 45 processed input features.

### 10.1 Combining Numerical and Categorical Features

The `hstack` function from SciPy was used to combine the two feature groups horizontally.

```python
from scipy.sparse import hstack, csr_matrix

X_train_processed = hstack([
    csr_matrix(X_train_scaled),
    X_train_encoded
]).tocsr()

X_test_processed = hstack([
    csr_matrix(X_test_scaled),
    X_test_encoded
]).tocsr()
```

The numerical arrays were converted into sparse matrices before combining them with the encoded categorical features.

The `.tocsr()` method converted the combined matrices into Compressed Sparse Row (CSR) format.

Sparse matrices are useful because One-Hot Encoding creates many zero values. Storing only non-zero values can reduce memory usage.

### 10.2 Final Processed Dataset

The final shapes were:

| Dataset           | Shape      |
| ----------------- | ---------- |
| X_train_processed | (5634, 45) |
| X_test_processed  | (1409, 45) |

The final feature count was calculated as:

\[
4 + 41 = 45
\]

The target variables remained separate:

- `y_train`: 5,634 target values.
- `y_test`: 1,409 target values.

This means that the data was successfully transformed into numerical matrices suitable for machine learning algorithms that support sparse input.

## 11. Summary of Preprocessing Results

The following table summarizes the major activities and their outcomes.

| Activity                       | Result                               |
| ------------------------------ | ------------------------------------ |
| Original dataset               | 7,043 rows and 21 columns            |
| Duplicate records              | 0                                    |
| Unique customer IDs            | 7,043                                |
| Missing values identified      | 11 in TotalCharges                   |
| Missing values handled         | Replaced with 0                      |
| Remaining missing values       | 0                                    |
| Potential IQR outliers         | 0 in investigated numerical features |
| Records removed                | 0                                    |
| CustomerID                     | Removed from input features          |
| Target encoding                | No = 0, Yes = 1                      |
| Input features before encoding | 19                                   |
| Training records               | 5,634                                |
| Testing records                | 1,409                                |
| Categorical features           | 15                                   |
| Encoded categorical columns    | 41                                   |
| Numerical features scaled      | 4                                    |
| Final processed features       | 45                                   |

## 12. Important Preprocessing Decisions

Several decisions were made during preprocessing to improve the quality and reliability of the machine learning workflow.

### 12.1 Preserving the Original Dataset

A copy of the original DataFrame was used for preprocessing. This allowed the original raw dataset to remain unchanged.

### 12.2 Replacing Missing TotalCharges Values with Zero

The 11 missing values were associated with customers whose tenure was zero. Replacing them with zero was selected as a reasonable representation of their accumulated charges.

### 12.3 Keeping All Records

No duplicate records or IQR outliers were identified. Therefore, no customer records were removed.

### 12.4 Removing the Customer Identifier

The `customerID` feature was removed because it is an identifier rather than a meaningful predictive customer attribute.

### 12.5 Using Stratified Splitting

Stratification preserved the churn distribution in both training and testing sets, which is especially important because the dataset has an imbalanced target variable.

### 12.6 Fitting Transformations on Training Data Only

The encoder and scaler were fitted using training data. The testing data was transformed using the learned preprocessing parameters.

This helped prevent data leakage.

## 13. Limitations and Future Improvements

Although the preprocessing stage was completed successfully, the workflow can be improved further.

### 13.1 Using ColumnTransformer

In this phase, numerical scaling and categorical encoding were performed separately.

In a later step, Scikit-learn's `ColumnTransformer` can combine these operations into a single preprocessing component.

It will automatically apply:

- StandardScaler to numerical features.
- OneHotEncoder to categorical features.

### 13.2 Using Pipeline

A Scikit-learn `Pipeline` can connect preprocessing and model training into one reusable workflow.

This is especially useful during cross-validation because preprocessing can be fitted independently inside each training fold.

It also helps ensure that new customer data receives the same transformations used during model training.

These improvements will be implemented during model development.

### 13.3 Class Imbalance

The target variable contains more non-churn customers than churn customers.

Therefore, accuracy alone may not provide a complete picture of model performance.

During model development and evaluation, precision, recall, F1-score, and confusion matrices will be considered. Class-weighting strategies may also be investigated.

## 14. Conclusion

The data preprocessing phase was completed successfully.

The original dataset contained 7,043 customer records and 21 columns. During preprocessing, the data was cleaned and validated, 11 missing `TotalCharges` values were identified and replaced with zero, and numerical features were investigated for potential outliers.

The customer identifier was removed from the predictive input features, and the target variable was converted into binary numerical values.

The dataset was then divided into training and testing sets using an 80:20 stratified split. Categorical features were transformed using One-Hot Encoding, while numerical features were standardized using StandardScaler.

Finally, the encoded categorical features and scaled numerical features were combined into processed matrices containing 45 features.

The final training matrix had a shape of **(5634, 45)**, while the testing matrix had a shape of **(1409, 45)**.

The processed data is now ready for the next stage: **Phase 5 — Model Development**, where different machine learning classification algorithms will be trained and compared to identify a suitable customer churn prediction model.

---

**Phase 4 Status: Completed**

**Next Phase:** Phase 5 — Model Development

**Notebook:** `notebooks/03_data_preprocessing.ipynb`
