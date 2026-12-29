# Phase 5 — Model Development

## 1. Introduction

After completing problem identification, dataset collection and understanding, exploratory data analysis, and data preprocessing, the project moved to Phase 5: Model Development.

The main objective of this phase was to develop machine learning classification models that can learn patterns from historical customer information and predict whether a customer is likely to leave a service (Churn) or remain with the service (No Churn).

Customer churn prediction is a binary classification problem because the target variable contains two possible classes:

- **0 — No Churn:** The customer remains with the service.
- **1 — Churn:** The customer has discontinued the service.

Four supervised machine learning algorithms were selected and implemented:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)

These algorithms were selected to compare different classification approaches, including linear classification, tree-based learning, ensemble learning, and margin-based classification.

Each model was developed using Python and Scikit-learn. Their performance was evaluated using five-fold stratified cross-validation on the training dataset.

The purpose was not simply to train models, but also to understand how they behave, compare their predictive performance, identify possible overfitting, and determine which model should proceed to final evaluation.

---

## 2. Development Environment and Libraries

The project was implemented in Python using Visual Studio Code and Jupyter Notebook.

The following libraries and tools were used:

| Library / Tool | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Loading and managing the dataset |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, model development, and evaluation |
| Jupyter Notebook | Interactive development and experimentation |
| Matplotlib / Seaborn | Data visualization in earlier project phases |

The following Scikit-learn modules were particularly important during this phase:

- `ColumnTransformer` — applies different preprocessing operations to numerical and categorical features.
- `StandardScaler` — standardizes numerical features.
- `OneHotEncoder` — converts categorical values into numerical representations.
- `Pipeline` — combines preprocessing and model training into one workflow.
- `LogisticRegression` — implements Logistic Regression.
- `DecisionTreeClassifier` — implements Decision Tree classification.
- `RandomForestClassifier` — implements Random Forest classification.
- `SVC` — implements Support Vector Machine classification.
- `CalibratedClassifierCV` — calibrates SVM scores to provide probability estimates.
- `StratifiedKFold` — creates stratified cross-validation folds.
- `cross_validate` — evaluates models using multiple scoring metrics.

---

## 3. Preparing the Training and Testing Data

Before training the models, the prepared dataset was loaded into the model development notebook.

### 3.1 Loading the dataset

The original CSV dataset was loaded using Pandas.

A copy of the dataset was created to perform the required preparation without modifying the original raw data.

### 3.2 Handling TotalCharges

During the previous preprocessing phase, the `TotalCharges` column was identified as a text column even though it represents numerical values.

It was converted into a numerical data type using:

```python
processed_df["TotalCharges"] = pd.to_numeric(
    processed_df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)
```

The 11 missing values resulting from the conversion were filled with zero. This decision was based on the earlier data investigation, which showed that all 11 records belonged to customers with zero tenure.

```python
processed_df["TotalCharges"] = (
    processed_df["TotalCharges"].fillna(0)
)
```

### 3.3 Separating features and target

The dataset was divided into input features and the target variable.

The `customerID` column was removed because it is an identifier and does not represent a meaningful customer behavior feature.

The target variable was converted into binary numerical values:

```python
X = processed_df.drop(
    columns=["customerID", "Churn"]
)

y = processed_df["Churn"].map({
    "No": 0,
    "Yes": 1
})
```

Here:

- `X` contains the 19 input features.
- `y` contains the binary churn target.

### 3.4 Splitting the dataset

The data was divided into training and testing sets using an 80:20 ratio.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

The `stratify=y` parameter was used to preserve approximately the same class distribution in both datasets.

The resulting dataset sizes were:

| Dataset | Number of samples |
|---|---:|
| Total dataset | 7,043 |
| Training dataset | 5,634 |
| Testing dataset | 1,409 |

The target distribution was approximately:

| Class | Percentage |
|---|---:|
| No Churn (0) | 73.46% |
| Churn (1) | 26.54% |

This distribution indicates class imbalance because the number of customers who did not churn was significantly greater than the number who churned.

The training dataset was used for model development and cross-validation. The testing dataset was kept separate for the final evaluation in Phase 6.

---

## 4. Feature Preprocessing for Model Development

Machine learning algorithms generally require numerical input. However, the customer dataset contains both numerical and categorical features.

Therefore, different preprocessing operations were required.

### 4.1 Identifying numerical and categorical features

The 19 input features were divided into two groups.

**Numerical features (4):**

```python
numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]
```

**Categorical features (15):**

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

### 4.2 Numerical feature scaling

Numerical features can have different ranges.

For example, `tenure` represents the number of months a customer has stayed with the service, while `MonthlyCharges` represents monetary charges.

StandardScaler was used to standardize numerical features so that their scales would be more comparable.

Standardization transforms values based on the training data's mean and standard deviation.

This is particularly useful for algorithms such as Logistic Regression and SVM, which can be sensitive to feature scales.

### 4.3 Categorical feature encoding

Categorical variables contain text values such as:

- Gender: Female, Male
- Contract: Month-to-month, One year, Two year
- PaymentMethod: Electronic check, Mailed check, and other categories.

These values cannot be directly used by the selected Scikit-learn classifiers.

OneHotEncoder was used to convert categorical values into numerical binary columns.

The option `handle_unknown="ignore"` was included so that previously unseen categories would not cause an error during transformation.

### 4.4 Creating the ColumnTransformer

A ColumnTransformer was created to apply the appropriate preprocessing operation to each feature group.

```python
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)
```

The preprocessor was fitted on the training data and used to inspect the transformed features.

The transformation produced:

| Dataset | Original features | Transformed features |
|---|---:|---:|
| Training | 19 | 45 |
| Testing | 19 | 45 |

The number of features increased from 19 to 45 because OneHotEncoder expanded categorical variables into separate binary columns.

The transformed feature names were also inspected to verify that numerical scaling and categorical encoding had been applied correctly.

### 4.5 Why preprocessing was included inside Pipelines

Although the preprocessing transformation was initially fitted and inspected separately for learning purposes, each model was ultimately developed using a Scikit-learn Pipeline.

This was important because the preprocessing operations must be learned from the appropriate training data.

During cross-validation, Scikit-learn clones the Pipeline and fits the preprocessing steps separately within each training fold.

This prevents validation-fold information from being used to fit the preprocessing transformations and helps avoid data leakage.

---

## 5. Development of the Classification Models

Four different classification algorithms were implemented.

Each model used the same general preprocessing workflow so that their performance could be compared fairly.

### 5.1 Logistic Regression

#### Description

Logistic Regression is a supervised machine learning algorithm commonly used for binary classification.

Despite its name, it is a classification algorithm rather than a regression algorithm in this project.

It estimates the probability that an input belongs to a particular class.

For this project, it estimates the probability that a customer will churn.

The predicted probability is used to classify a customer as either Churn or No Churn according to the classification threshold.

#### Implementation

The Logistic Regression model was created using Scikit-learn.

```python
logistic_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ]
)
```

The parameter `max_iter=1000` allows the optimization algorithm more iterations to converge during training.

The model was trained using:

```python
logistic_pipeline.fit(X_train, y_train)
```

#### Model inspection

After training, the model's internal properties were inspected.

The model produced:

- Classes: `[0, 1]`
- Number of input features: 45
- Coefficient shape: `(1, 45)`
- Intercept: approximately `-0.5730`

The 45 coefficients correspond to the 45 transformed input features.

The coefficients represent the direction and strength of each feature's contribution to the model's estimated log-odds of churn, holding other features constant.

Positive coefficients increase the estimated tendency toward churn, while negative coefficients decrease it. These relationships should not be interpreted as proof of causation.

---

### 5.2 Decision Tree Classifier

#### Description

A Decision Tree is a supervised learning algorithm that makes predictions by applying a sequence of decision rules.

It divides the dataset into smaller groups based on feature values.

For example, a decision tree might split customers according to contract type, tenure, or monthly charges.

Each internal node represents a decision, each branch represents an outcome, and each leaf represents a final prediction.

Decision Trees can learn complex relationships and are relatively easy to interpret.

However, a tree that becomes too complex may memorize the training data rather than learn patterns that generalize to unseen customers.

This problem is known as overfitting.

#### Implementation

The Decision Tree model was created using:

```python
decision_tree_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            DecisionTreeClassifier(
                random_state=42
            )
        )
    ]
)
```

The parameter `random_state=42` was used to make the experiment reproducible.

The model was trained using:

```python
decision_tree_pipeline.fit(X_train, y_train)
```

#### Model inspection

After training, the following properties were observed:

- Classes: `[0, 1]`
- Number of input features: 45
- Tree depth: 23
- Number of leaf nodes: 1,102

The tree had a considerable number of leaf nodes and a relatively large depth.

This suggested that the model might be learning very specific patterns in the training data.

The cross-validation results were later used to investigate whether this complexity caused overfitting.

---

### 5.3 Random Forest Classifier

#### Description

Random Forest is an ensemble learning algorithm that combines multiple Decision Trees to produce a final prediction.

Instead of relying on a single tree, it trains multiple trees using different samples and feature selections.

For classification, the individual trees contribute to the final class prediction through voting.

Combining multiple trees can improve generalization and reduce the instability of a single Decision Tree.

However, Random Forest can still overfit depending on the dataset and model configuration.

#### Implementation

The Random Forest model was created using:

```python
random_forest_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        )
    ]
)
```

The parameter `n_estimators=100` specifies that the model should contain 100 Decision Trees.

The parameter `random_state=42` supports reproducibility.

The model was trained using:

```python
random_forest_pipeline.fit(X_train, y_train)
```

#### Model inspection

After training, the model properties were inspected.

The model contained:

- Classes: `[0, 1]`
- Number of input features: 45
- Number of trees: 100

The model was then evaluated using the same five-fold cross-validation strategy as the other classifiers.

---

### 5.4 Support Vector Machine (SVM)

#### Description

Support Vector Machine is a supervised learning algorithm that attempts to find a decision boundary separating different classes.

The decision boundary is selected to maximize the margin between the classes.

SVM can also use kernel functions to model more complex relationships between input features.

For this project, the default SVC configuration was used.

Because SVM is sensitive to feature scales, numerical standardization was included in the preprocessing Pipeline.

#### Implementation

The base classifier was created using Scikit-learn's `SVC`.

To obtain probability estimates, `CalibratedClassifierCV` was used.

```python
svm_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            CalibratedClassifierCV(
                estimator=SVC(),
                method="sigmoid",
                cv=5
            )
        )
    ]
)
```

The calibration method was set to `sigmoid`, and five-fold internal calibration was configured.

This approach was used because the SVC probability option is deprecated in the installed Scikit-learn version.

The model was trained using:

```python
svm_pipeline.fit(X_train, y_train)
```

#### Model inspection

The trained SVM Pipeline was inspected to confirm:

- The base estimator was SVC.
- The calibration method was sigmoid.
- The number of internal calibration folds was five.
- Five calibrated classifiers were created.

The SVM model was then evaluated using the same external cross-validation strategy used for the other models.

---

## 6. Model Evaluation Using Cross-Validation

After developing all four models, their performance was evaluated using five-fold stratified cross-validation.

### 6.1 Why cross-validation was used

A single training and validation split may produce results that depend heavily on how the data was divided.

Cross-validation provides a more reliable way to estimate model performance by evaluating the model on multiple different validation subsets.

In five-fold cross-validation, the training dataset is divided into five approximately equal folds.

The process works as follows:

1. The training dataset is divided into five folds.
2. Four folds are used to train the model.
3. The remaining fold is used for validation.
4. The process is repeated until every fold has served as the validation fold.
5. The five validation scores are averaged to obtain the mean performance.

This means each observation is used for validation once and for training in the other four iterations.

### 6.2 Stratified cross-validation

The `StratifiedKFold` method was used rather than ordinary KFold.

```python
cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

Stratification helps preserve the approximate proportion of churn and non-churn customers in each fold.

This is important because the dataset has an imbalanced target distribution.

The `shuffle=True` parameter randomly shuffles the observations before dividing them into folds.

The `random_state=42` parameter makes the fold generation reproducible.

### 6.3 Evaluation metrics

Five evaluation metrics were used.

**Accuracy**

Accuracy measures the proportion of all predictions that are correct.

It provides an overall measure of classification performance.

However, accuracy alone may be misleading for an imbalanced dataset because a model can obtain a relatively high score by predicting the majority class more frequently.

**Precision**

Precision measures the proportion of customers predicted as churners who actually churned.

High precision means fewer false positive churn predictions.

This is useful when businesses want to avoid spending resources on customers who were incorrectly identified as likely to leave.

**Recall**

Recall measures the proportion of actual churners correctly identified by the model.

High recall means the model identifies more customers who are genuinely at risk of leaving.

Recall is important because failing to identify a customer who is about to leave represents a missed opportunity for possible retention action.

**F1-score**

F1-score combines precision and recall into a single metric using their harmonic mean.

It is useful when both false positive and false negative predictions matter.

For this project, F1-score was given particular attention because the model needs to balance identifying churners with avoiding too many incorrect churn predictions.

**ROC-AUC**

ROC-AUC measures the model's ability to distinguish between the positive and negative classes across different classification thresholds.

A higher ROC-AUC generally indicates better separation between churn and non-churn customers.

It provides additional information beyond accuracy, precision, recall, and F1-score.

### 6.4 Configuring the scoring metrics

The following scoring dictionary was used:

```python
scoring_metrics = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}
```

For precision, recall, and F1-score, the positive class was class 1, representing customers who churned.

This ensured that the evaluation focused on the model's ability to identify churners rather than only predicting the majority non-churn class.

### 6.5 Performing cross-validation

The `cross_validate` function was used to evaluate each Pipeline.

For example, Logistic Regression was evaluated using:

```python
logistic_cv_results = cross_validate(
    logistic_pipeline,
    X_train,
    y_train,
    cv=cv_strategy,
    scoring=scoring_metrics,
    return_train_score=True,
    n_jobs=-1
)
```

The same process was applied to Decision Tree, Random Forest, and SVM.

The parameter `return_train_score=True` was included to compare training performance with validation performance.

The parameter `n_jobs=-1` was used for the first three models to allow parallel processing. SVM was evaluated using `n_jobs=1` to reduce memory pressure because its internal calibration also involved cross-validation.

Importantly, the external cross-validation process used only `X_train` and `y_train`. The separate test dataset was not used during these experiments.

For SVM, the five-fold calibration was performed internally within each external training fold.

---

## 7. Cross-Validation Results

The following table presents the mean validation scores obtained from the five-fold cross-validation experiments.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8021 | 0.6529 | 0.5431 | 0.5923 | 0.8462 |
| Decision Tree | 0.7267 | 0.4855 | 0.4970 | 0.4909 | 0.6534 |
| Random Forest | 0.7852 | 0.6260 | 0.4742 | 0.5394 | 0.8178 |
| SVM | 0.8037 | 0.6982 | 0.4589 | 0.5535 | 0.8063 |

### 7.1 Logistic Regression results

Logistic Regression achieved:

- Mean accuracy: 0.8021
- Mean precision: 0.6529
- Mean recall: 0.5431
- Mean F1-score: 0.5923
- Mean ROC-AUC: 0.8462

The model achieved the highest validation F1-score, recall, and ROC-AUC among the four evaluated models.

Its training F1-score was approximately 0.6023, while its validation F1-score was approximately 0.5923.

The relatively small difference between training and validation performance suggests that the model generalizes reasonably well to unseen validation folds.

These results make Logistic Regression the strongest overall candidate in the current experiments.

### 7.2 Decision Tree results

Decision Tree achieved:

- Mean accuracy: 0.7267
- Mean precision: 0.4855
- Mean recall: 0.4970
- Mean F1-score: 0.4909
- Mean ROC-AUC: 0.6534

The model had the weakest overall validation performance.

Its training F1-score was approximately 0.9968, while its validation F1-score was only approximately 0.4909.

This large difference indicates substantial overfitting.

The tree's depth of 23 and 1,102 leaf nodes provide additional evidence that the model became very complex.

Although the model learned the training data extremely well, it did not maintain similar performance on unseen validation folds.

### 7.3 Random Forest results

Random Forest achieved:

- Mean accuracy: 0.7852
- Mean precision: 0.6260
- Mean recall: 0.4742
- Mean F1-score: 0.5394
- Mean ROC-AUC: 0.8178

Random Forest performed better than Decision Tree on most validation metrics, but it did not outperform Logistic Regression.

Its training F1-score was approximately 0.9968, compared with a validation F1-score of approximately 0.5394.

This large gap suggests that the model also experienced overfitting under the current configuration.

The use of 100 trees did not automatically guarantee better generalization.

Further experiments with parameters such as maximum tree depth and minimum samples per leaf could potentially improve its performance.

### 7.4 SVM results

SVM achieved:

- Mean accuracy: 0.8037
- Mean precision: 0.6982
- Mean recall: 0.4589
- Mean F1-score: 0.5535
- Mean ROC-AUC: 0.8063

SVM achieved the highest accuracy and precision among the four models.

Its precision of approximately 0.6982 indicates that it produced fewer false positive churn predictions relative to its predicted churn cases than the other models.

However, its recall was approximately 0.4589, which was lower than Logistic Regression.

Its validation F1-score was approximately 0.5535.

The training F1-score was approximately 0.5913, showing a relatively small training-validation gap compared with the tree-based models.

Although SVM demonstrated good precision, its lower recall and F1-score made it less suitable than Logistic Regression as the leading candidate when balancing churn detection performance.

---

## 8. Training and Validation Performance Comparison

In addition to comparing validation metrics, training F1-scores were examined to investigate possible overfitting.

The mean training and validation F1-scores were:

| Model | Training F1 | Validation F1 |
|---|---:|---:|
| Logistic Regression | 0.6023 | 0.5923 |
| Decision Tree | 0.9968 | 0.4909 |
| Random Forest | 0.9968 | 0.5394 |
| SVM | 0.5913 | 0.5535 |

### Interpretation

**Logistic Regression:** The difference between training and validation F1-scores was small. This suggests reasonable generalization.

**Decision Tree:** The model achieved almost perfect training F1 but much lower validation F1. This is strong evidence of overfitting.

**Random Forest:** The training F1-score was also very high, while its validation F1-score was considerably lower. This suggests overfitting under the current configuration.

**SVM:** The training and validation scores were relatively close, suggesting more consistent generalization than the tree-based models.

These findings demonstrate that a model's training performance alone is not sufficient to determine whether it is suitable for real-world predictions.

A model must also perform well on data that was not used to train it.

---

## 9. Overall Model Comparison and Preliminary Selection

After evaluating the four models, Logistic Regression showed the strongest overall validation performance.

The comparison revealed the following:

| Evaluation criterion | Best-performing model |
|---|---|
| Accuracy | SVM |
| Precision | SVM |
| Recall | Logistic Regression |
| F1-score | Logistic Regression |
| ROC-AUC | Logistic Regression |

Although SVM achieved slightly higher accuracy and precision, Logistic Regression achieved better recall, F1-score, and ROC-AUC.

The project places particular importance on identifying customers who are likely to churn. Missing a customer who is genuinely at risk can represent a lost opportunity for a business to take possible retention action.

Therefore, recall and F1-score are important considerations when selecting the model.

Based on these considerations, Logistic Regression was selected as the preliminary leading model.

This is not yet the final model selection. The model will be evaluated on the separate test dataset in Phase 6 to obtain an independent estimate of its final performance.

---

## 10. Experimental Limitations and Possible Improvements

The experiments conducted in this phase provide a useful baseline, but several limitations should be considered.

### 10.1 Class imbalance

The dataset contains approximately 73.46% non-churn customers and 26.54% churn customers.

This imbalance can affect how classifiers learn the two classes.

Although stratified cross-validation preserves the class distribution across folds, it does not eliminate the underlying imbalance.

Future experiments could investigate class weighting, such as `class_weight="balanced"`, to determine whether recall for churn customers can be improved.

### 10.2 Model hyperparameters

The models were initially trained using baseline configurations.

For example:

- Logistic Regression used `max_iter=1000`.
- Decision Tree used `random_state=42`.
- Random Forest used 100 trees and `random_state=42`.
- SVM used the default SVC configuration with sigmoid probability calibration.

Systematic hyperparameter tuning was not performed in these baseline experiments.

Future work could investigate parameters such as tree depth, minimum samples per leaf, regularization strength, and SVM kernel settings.

### 10.3 Overfitting

Decision Tree and Random Forest showed substantial differences between training and validation F1-scores.

This suggests that additional regularization or model complexity control may be useful.

### 10.4 Dataset limitations

The dataset represents a fictional telecom company and contains historical telecom customer information.

The resulting model should not be assumed to generalize to other industries or directly represent customer behavior in Ethiopia.

Real-world deployment would require validation using relevant data from the intended business environment.

### 10.5 No final test evaluation yet

The testing dataset was deliberately not used for training, cross-validation, or model selection (it is transformed only for shape inspection in `04_model_development.ipynb`).

This was done to preserve an independent dataset for the final evaluation.

Therefore, the cross-validation results in this phase should be treated as model development estimates rather than final test performance.

---

## 11. Saving Experimental Results

The mean cross-validation results were organized into a Pandas DataFrame.

The results were saved as a CSV file for future analysis and inclusion in the final project report.

File location:

```text
reports/results/cross_validation_results.csv
```

The file contains the following information for each model:

- Model name
- Mean validation accuracy
- Mean validation precision
- Mean validation recall
- Mean validation F1-score
- Mean validation ROC-AUC
- Mean training F1-score

This makes the experimental results easier to reproduce, compare, and reference during the final reporting stage.

---

## 12. Phase 5 Conclusion

In this phase, four supervised machine learning classification models were successfully developed using Scikit-learn.

A common preprocessing workflow was implemented using ColumnTransformer and Pipeline. This ensured that numerical and categorical features were handled consistently and that preprocessing was fitted correctly during cross-validation.

The four models were evaluated using five-fold stratified cross-validation on the training dataset.

The experiments showed that:

- Logistic Regression provided the strongest overall validation performance.
- SVM achieved the highest accuracy and precision.
- Decision Tree demonstrated substantial overfitting.
- Random Forest also showed evidence of overfitting under its current configuration.

Logistic Regression was therefore selected as the leading candidate for the next phase because it achieved the highest validation F1-score, recall, and ROC-AUC.

The cross-validation results were saved in `reports/results/cross_validation_results.csv`.

The next phase, **Phase 6 — Model Evaluation and Comparison**, will evaluate the selected model using the previously untouched test dataset.

This final evaluation will include accuracy, precision, recall, F1-score, confusion matrix, classification report, and further interpretation of the model's ability to identify customers who churn.

The results from Phase 6 will be used to confirm the final model selection before integrating the model into the functional Customer Churn Prediction System.