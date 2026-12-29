# Phase 6: Model Evaluation and Comparison

## 1. Introduction

The objective of Phase 6 was to evaluate and compare the machine learning models developed in Phase 5 of the Customer Churn Prediction System project.

Four classification algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)

The purpose was to determine how effectively each model predicts whether a customer will leave a service (Churn) or remain with the service (No Churn).

The evaluation used several performance metrics, confusion matrices, classification reports, and a comparison between cross-validation and test results. Based on these experiments, the most appropriate model was selected for the next stage of the project.

## 2. Evaluation Environment and Methodology

### 2.1 Tools and Libraries

The following Python libraries and tools were used:

- **Pandas:** Organizing evaluation results and creating comparison tables.
- **NumPy:** Numerical operations.
- **Scikit-learn:** Generating predictions and calculating evaluation metrics.
- **Matplotlib:** Creating visualizations.
- **Seaborn:** Creating confusion matrix heatmaps and comparison charts.
- **Joblib:** Loading previously trained machine learning pipelines.

### 2.2 Dataset Preparation

The original Telco Customer Churn dataset was loaded again, and the same preprocessing operations and train-test split used in Phase 5 were reproduced.

The dataset was divided using an 80% training and 20% testing split.

| Dataset | Number of Records |
|---|---:|
| Training set | 5,634 |
| Testing set | 1,409 |
| Total | 7,043 |

The split used the following settings:

- Test size: 20%
- Random state: 42
- Stratification: Enabled

Stratification ensured that the original target-class distribution was maintained in both subsets.

The test set contained:

| Class | Meaning | Records | Percentage |
|---|---|---:|---:|
| 0 | No Churn | 1,035 | 73.46% |
| 1 | Churn | 374 | 26.54% |
| **Total** | | **1,409** | **100%** |

The test set was kept separate from model training and was used to measure performance on records not used during training.

### 2.3 Loading the Trained Models

The four trained machine learning pipelines from Phase 5 were saved using Joblib and loaded into the Phase 6 notebook.

Each pipeline included its preprocessing steps and trained classification algorithm.

The models were loaded as follows:

- Logistic Regression pipeline
- Decision Tree pipeline
- Random Forest pipeline
- SVM pipeline

Using the saved pipelines ensured that the evaluation used the same trained models and preprocessing configurations developed in Phase 5.

### 2.4 Generating Predictions

Each model generated two types of outputs:

1. **Class predictions:** The predicted class, either 0 (No Churn) or 1 (Churn).
2. **Churn probabilities:** The estimated probability that a customer belongs to the Churn class.

The class predictions were used to calculate Accuracy, Precision, Recall, F1-score, and confusion matrices.

The predicted probabilities were used to calculate ROC-AUC.

All four models successfully generated predictions for the 1,409 test records.

## 3. Evaluation Metrics

Several metrics were used to evaluate the models because each metric measures a different aspect of classification performance.

### 3.1 Accuracy

Accuracy measures the proportion of all predictions that are correct.

**Formula:**

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Where:

- TP: True Positive
- TN: True Negative
- FP: False Positive
- FN: False Negative

Accuracy is useful for measuring overall classification performance. However, it may be misleading when one class has significantly more records than another.

### 3.2 Precision

Precision measures how many customers predicted as Churn actually belong to the Churn class.

**Formula:**

Precision = TP / (TP + FP)

High precision means that fewer customers who would remain with the service are incorrectly identified as likely to leave.

This is important because unnecessary retention campaigns may waste business resources.

### 3.3 Recall

Recall measures how many actual churn customers were correctly identified by the model.

**Formula:**

Recall = TP / (TP + FN)

Recall is especially important in this project because identifying customers who may leave gives a business an opportunity to investigate their concerns and consider suitable retention strategies.

A low recall means that many customers who actually leave are missed by the prediction system.

### 3.4 F1-score

The F1-score is the harmonic mean of Precision and Recall.

**Formula:**

F1-score = 2 × (Precision × Recall) / (Precision + Recall)

It provides a balance between Precision and Recall.

This metric is particularly useful for the Customer Churn Prediction System because both incorrectly identifying customers and missing actual churn customers matter.

### 3.5 Confusion Matrix

A confusion matrix shows the number of correct and incorrect predictions for each class.

It contains four values:

- True Negative (TN): Correctly predicted No Churn.
- False Positive (FP): Predicted Churn, but the actual class was No Churn.
- False Negative (FN): Predicted No Churn, but the actual class was Churn.
- True Positive (TP): Correctly predicted Churn.

The confusion matrix helps explain the types of prediction errors made by each model.

### 3.6 ROC-AUC

ROC-AUC measures how well a model distinguishes between the two classes across different classification thresholds.

A higher ROC-AUC indicates better ability to rank customers who will churn above those who will not.

ROC-AUC was included as an additional evaluation metric to provide further information about the models' classification ability.

## 4. Test Set Evaluation Results

After generating predictions, the evaluation metrics were calculated for all four models.

### 4.1 Overall Performance Comparison

The following table presents the test-set evaluation results.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | **0.6040** | **0.8421** |
| Decision Tree | 0.7211 | 0.4755 | 0.4920 | 0.4836 | 0.6477 |
| Random Forest | 0.7864 | 0.6254 | 0.4866 | 0.5474 | 0.8185 |
| SVM | 0.7906 | **0.6574** | 0.4412 | 0.5280 | 0.7975 |

### 4.2 Results Interpretation

**Logistic Regression**

Logistic Regression achieved an accuracy of 0.8055, meaning that approximately 80.55% of its predictions were correct.

It achieved the highest Recall (0.5588), F1-score (0.6040), and ROC-AUC (0.8421) among the four evaluated models.

This indicates that it provided the strongest overall balance between identifying churn customers and maintaining good classification performance.

**Decision Tree**

The Decision Tree achieved an accuracy of 0.7211 and an F1-score of 0.4836.

Its performance was the weakest among the four models. The results suggest that the trained tree did not generalize as effectively to unseen test records.

**Random Forest**

Random Forest achieved an accuracy of 0.7864, an F1-score of 0.5474, and an ROC-AUC of 0.8185.

It performed better than the Decision Tree but did not outperform Logistic Regression on the most important churn-identification metrics.

**Support Vector Machine (SVM)**

SVM achieved the highest Precision at 0.6574, slightly above Logistic Regression's 0.6572.

However, its Recall was 0.4412, meaning it identified a smaller proportion of actual churn customers. Its F1-score was also lower than Logistic Regression's.

### 4.3 Main Observation

Logistic Regression produced the highest F1-score and Recall, while SVM produced the highest Precision by a very small margin.

Because the project's objective includes identifying customers who may leave a service, Recall and F1-score are important considerations.

Therefore, Logistic Regression demonstrated the strongest overall test-set performance for this project.

## 5. Confusion Matrix Analysis

Confusion matrices were generated for all four models to understand their prediction errors.

### 5.1 Confusion Matrix Results

The following matrices use the convention:

- Rows represent actual classes.
- Columns represent predicted classes.
- The first row and column represent No Churn.
- The second row and column represent Churn.

**Logistic Regression**

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 926 | 109 |
| Actual Churn | 165 | 209 |

Interpretation:

- 926 customers who did not churn were correctly identified.
- 109 customers were incorrectly predicted as Churn.
- 165 actual churn customers were missed.
- 209 actual churn customers were correctly identified.

**Decision Tree**

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 832 | 203 |
| Actual Churn | 190 | 184 |

Interpretation:

- 832 No Churn customers were correctly identified.
- 203 customers were incorrectly predicted as Churn.
- 190 actual churn customers were missed.
- 184 actual churn customers were correctly identified.

**Random Forest**

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 926 | 109 |
| Actual Churn | 192 | 182 |

Interpretation:

- 926 No Churn customers were correctly identified.
- 109 customers were incorrectly predicted as Churn.
- 192 actual churn customers were missed.
- 182 actual churn customers were correctly identified.

**Support Vector Machine (SVM)**

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 949 | 86 |
| Actual Churn | 209 | 165 |

Interpretation:

- 949 No Churn customers were correctly identified.
- 86 customers were incorrectly predicted as Churn.
- 209 actual churn customers were missed.
- 165 actual churn customers were correctly identified.

### 5.2 Confusion Matrix Comparison

Logistic Regression correctly identified the largest number of actual churn customers (209).

SVM produced the fewest false positive predictions (86), but it also missed 209 actual churn customers.

Random Forest correctly identified 182 churn customers, while Decision Tree correctly identified 184.

These results demonstrate why evaluating only overall accuracy is insufficient. A model may achieve good accuracy while missing many customers who actually leave.

The combined confusion matrix visualization is saved at:

`reports/figures/confusion_matrices.png`

## 6. Classification Report Analysis

Classification reports were generated to examine the performance of each model separately for the No Churn and Churn classes.

### 6.1 Classification Report Comparison

| Model | Class | Precision | Recall | F1-score |
|---|---|---:|---:|---:|
| Logistic Regression | No Churn | 0.8488 | 0.8947 | 0.8711 |
| Logistic Regression | Churn | 0.6572 | 0.5588 | 0.6040 |
| Decision Tree | No Churn | 0.8141 | 0.8039 | 0.8089 |
| Decision Tree | Churn | 0.4755 | 0.4920 | 0.4836 |
| Random Forest | No Churn | 0.8283 | 0.8947 | 0.8602 |
| Random Forest | Churn | 0.6254 | 0.4866 | 0.5474 |
| SVM | No Churn | 0.8195 | 0.9169 | 0.8655 |
| SVM | Churn | 0.6574 | 0.4412 | 0.5280 |

### 6.2 Interpretation

All four models performed better when predicting No Churn than when predicting Churn.

One important reason is the class imbalance in the dataset. Approximately 73.46% of the records belong to No Churn, while 26.54% belong to Churn.

Logistic Regression achieved the highest F1-score for the Churn class (0.6040) and the highest Churn Recall (0.5588).

SVM achieved slightly higher Churn Precision than Logistic Regression, but its Churn Recall was lower.

These findings confirm that identifying customers who may leave remains more difficult than identifying customers who remain with the service.

## 7. Cross-Validation and Test Performance Comparison

During Phase 5, five-fold stratified cross-validation was performed using only the training dataset.

In Phase 6, the trained models were evaluated using the separate test dataset.

Comparing these results helps us understand whether model performance remained reasonably consistent on unseen data.

### 7.1 Cross-Validation and Test Results

| Model | CV F1-score | Test F1-score | CV ROC-AUC | Test ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5923 | 0.6040 | 0.8462 | 0.8421 |
| Decision Tree | 0.4909 | 0.4836 | 0.6534 | 0.6477 |
| Random Forest | 0.5394 | 0.5474 | 0.8178 | 0.8185 |
| SVM | 0.5535 | 0.5280 | 0.8063 | 0.7975 |

### 7.2 Generalization Differences

The difference was calculated as:

**Difference = Test Score − Cross-Validation Score**

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | +0.0034 | +0.0043 | +0.0157 | +0.0117 | -0.0041 |
| Decision Tree | -0.0056 | -0.0100 | -0.0050 | -0.0073 | -0.0057 |
| Random Forest | +0.0011 | -0.0006 | +0.0124 | +0.0080 | +0.0007 |
| SVM | -0.0131 | -0.0409 | -0.0177 | -0.0255 | -0.0088 |

### 7.3 Generalization Analysis

**Logistic Regression**

The cross-validation and test results were close. Its test F1-score was slightly higher than its cross-validation F1-score.

This indicates reasonably consistent performance across the validation folds and the test dataset.

**Decision Tree**

The Decision Tree had a very high training F1-score of approximately 0.9968, compared with a cross-validation F1-score of 0.4909.

This large difference is strong evidence of overfitting. The model learned the training data very closely but performed considerably worse on unseen records.

**Random Forest**

Random Forest also had a training F1-score of approximately 0.9968, compared with a cross-validation F1-score of 0.5394.

This suggests overfitting, although its validation and test results were reasonably close to each other.

**SVM**

SVM showed a smaller training-to-validation F1 difference than the Decision Tree and Random Forest. Its test performance was somewhat lower than its cross-validation performance.

### 7.4 Overall Observation

Logistic Regression demonstrated the strongest balance of predictive performance and consistency.

The Decision Tree and Random Forest showed substantial differences between training and validation F1-scores, indicating that their training performance did not translate well to unseen data.

The generalization comparison supported Logistic Regression as the leading candidate.

## 8. Final Model Selection

After comparing the four models using multiple evaluation metrics, **Logistic Regression was selected as the final model** for the Customer Churn Prediction System.

### 8.1 Reasons for Selecting Logistic Regression

The selection was based on the following observations:

1. **Highest test F1-score:** Logistic Regression achieved 0.6040, the best result among the four models.
2. **Highest test Recall:** It achieved 0.5588, identifying the largest proportion of actual churn customers.
3. **Highest test ROC-AUC:** It achieved 0.8421, demonstrating the strongest ability to distinguish between churn and non-churn customers.
4. **Consistent performance:** Its cross-validation F1-score (0.5923) and test F1-score (0.6040) were close.
5. **Reasonable balance:** It achieved good Precision (0.6572) while maintaining the highest Recall and F1-score.

Although SVM achieved slightly higher Precision, Logistic Regression provided a better balance between Precision and Recall.

### 8.2 Final Model Performance

| Metric | Final Result |
|---|---:|
| Accuracy | 0.8055 |
| Precision | 0.6572 |
| Recall | 0.5588 |
| F1-score | 0.6040 |
| ROC-AUC | 0.8421 |

### 8.3 Final Model Limitations

Although Logistic Regression was the best-performing model among those tested, its performance is not perfect.

It correctly identified 209 of the 374 actual churn customers but missed 165.

This means that approximately 44.12% of actual churn customers in the test set were not identified by the model.

Therefore, the model should be considered a decision-support tool rather than a system that guarantees accurate identification of every customer who will leave.

### 8.4 Subgroup Fairness Evaluation

As committed in the project proposal and Phase 2 report, the final Logistic Regression model's test-set performance was evaluated across `gender` and `SeniorCitizen` subgroups.

| Attribute | Group | Count | Base Churn Rate | Predicted Churn Rate | Accuracy | Precision | Recall | F1-score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gender | Female | 687 | 0.2809 | 0.2213 | 0.7918 | 0.6645 | 0.5233 | 0.5855 |
| gender | Male | 722 | 0.2507 | 0.2299 | 0.8186 | 0.6506 | 0.5967 | 0.6225 |
| SeniorCitizen | 0 | 1,187 | 0.2325 | 0.1887 | 0.8214 | 0.6429 | 0.5217 | 0.5760 |
| SeniorCitizen | 1 | 222 | 0.4414 | 0.4234 | 0.7207 | 0.6915 | 0.6633 | 0.6771 |

**Key observations:**

- **Gender:** Predicted churn rates (`0.2213` vs `0.2299`) and Precision (`0.6645` vs `0.6506`) are closely aligned across Female and Male customers, though Recall is modestly lower for Female customers (`0.5233` vs `0.5967`) on this test split.
- **SeniorCitizen:** Predicted churn rates (`0.4234` vs `0.1887`) closely track the underlying base churn rates (`0.4414` vs `0.2325`). Senior customers show higher Recall (`0.6633`) and F1 (`0.6771`) alongside lower overall Accuracy (`0.7207` vs `0.8214`), reflecting their larger churn proportion in the dataset.

In any real-world deployment, retention teams should monitor subgroup error rates continuously and ensure predictions are used only to offer supportive retention outreach rather than punitive actions.

## 9. Saved Evaluation Results and Visualizations

All important evaluation outputs were saved for reproducibility and use in the final project report.

### 9.1 Saved Result Files

The following CSV files were saved in `reports/results/`:

| File | Description |
|---|---|
| `cross_validation_results.csv` | Cross-validation performance from Phase 5 |
| `test_evaluation_results.csv` | Test-set evaluation metrics |
| `cv_test_comparison.csv` | Comparison of cross-validation and test results |
| `generalization_differences.csv` | Differences between test and cross-validation metrics |
| `classification_report_comparison.csv` | Class-specific classification metrics |
| `fairness_subgroup_evaluation.csv` | Subgroup fairness metrics (`gender`, `SeniorCitizen`) for the final model |

### 9.2 Saved Visualizations

The following figures were saved in `reports/figures/`:

| File | Description |
|---|---|
| `confusion_matrices.png` | Confusion matrices for all four models |
| `model_comparison.png` | Bar charts comparing the five test metrics |

These files provide evidence of the experiments and support the analysis presented in this phase.

## 10. Limitations and Possible Improvements

Despite the successful evaluation, several limitations remain.

### 10.1 Class Imbalance

The dataset contains substantially more No Churn records than Churn records.

This imbalance may influence the models' ability to identify the minority Churn class.

Future work could investigate class weighting, resampling techniques, or different classification thresholds.

### 10.2 Model Performance

The selected Logistic Regression model achieved a Churn Recall of 0.5588.

This means that further improvements are needed to identify a larger proportion of customers who may leave.

### 10.3 Hyperparameter Optimization

The models were evaluated using their selected configurations from Phase 5. Extensive hyperparameter optimization was not performed.

Future work could use Grid Search or Randomized Search to investigate whether improved configurations produce better results.

### 10.4 Dataset Limitations

The dataset represents a particular telecommunications context and does not establish that the model will perform equally well for other industries or customer populations.

A real deployment would require validation using relevant, representative customer data.

### 10.5 Model Selection and Test-Set Use

The test results were examined for all four models during comparison and selection. Therefore, the test set was not completely untouched by the model-selection process.

Cross-validation results provide an important independent comparison within the training data, but a further evaluation on a new external dataset would provide stronger evidence of generalization.

## 11. Conclusion

In this phase, four machine learning classification algorithms were evaluated and compared using the test dataset containing 1,409 customer records.

Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, and classification reports were used to understand the performance of each model.

The results showed that Logistic Regression achieved the strongest overall performance for the project, with an accuracy of 0.8055, Precision of 0.6572, Recall of 0.5588, F1-score of 0.6040, and ROC-AUC of 0.8421.

The Decision Tree and Random Forest showed evidence of overfitting based on their training and cross-validation F1-scores. SVM achieved slightly higher Precision but lower Recall and F1-score than Logistic Regression.

Therefore, Logistic Regression was selected as the final model for the Customer Churn Prediction System.

The selected model and its evaluation results will be used in **Phase 7: System Development**, where a functional interface will be developed to allow users to enter customer information and receive churn predictions.

---

**Phase 6 Status: Completed**

**Selected Final Model: Logistic Regression**

**Next Phase: Phase 7 — System Development**