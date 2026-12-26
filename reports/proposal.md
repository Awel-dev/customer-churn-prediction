# HAWASSA UNIVERSITY

**Institute of Technology, Department of Electrical and Computer Engineering**

# Introduction to Artificial Intelligence: Project Proposal

## Design and Implementation of a Machine Learning-Based Customer Churn Prediction System

**Group 8**

**Members (Name and ID):** ___________________________________

**Instructor:** ____________________  
**Date:** ____________________

---

## 1. Introduction and Background

Customer retention is an important concern for businesses and organizations that provide products or services. When customers stop using a company's products or services, the organization may lose revenue and need to spend additional resources attracting new customers.

Machine learning can identify patterns in historical customer data and estimate whether a customer is likely to discontinue using a company's products or services. By analyzing customer characteristics, account information, service usage, and other relevant factors, a predictive model can help organizations identify customers who may be at risk of leaving.

This project proposes the design and implementation of a machine learning-based system that analyzes customer information and predicts the likelihood of customer churn.

## 2. Problem Statement

Businesses and organizations may find it difficult to identify customers who are likely to stop using their products or services before they leave. Without systematic analysis of customer information, identifying potential churn risks and taking timely retention actions can be challenging.

This project addresses the problem by developing a machine learning classification system that learns from historical customer data and predicts whether a customer is likely to churn or remain.

## 3. General Objective

To design and implement a machine learning-based system that predicts whether a customer is likely to discontinue using a company's products or services.

## 4. Specific Objectives

- To collect, understand, and describe a suitable customer churn dataset.
- To explore the dataset and identify patterns associated with customer churn.
- To clean and preprocess the data for machine learning.
- To train at least three classification algorithms.
- To evaluate and compare the performance of the trained models.
- To select the most suitable model based on appropriate evaluation metrics.
- To develop an application that accepts customer information and provides a churn prediction with an estimated probability.

## 5. Proposed Dataset

The project will use the **Telco Customer Churn dataset**, published on Kaggle:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset contains 7,043 customer records and 21 columns, including a customer ID, 19 input features covering customer demographics, services, and account information, and the target variable, `Churn`.

The dataset contains 1,869 customers who churned (approximately 26.5%). The data describes a fictional telecommunications company.

Although the selected dataset comes from the telecommunications industry, the project addresses the broader customer churn prediction problem. The dataset will serve as the training and evaluation source for the academic prototype. Its industry-specific nature will be considered when interpreting results, and the model will not be assumed to generalize to other industries without additional validation.

The dataset statistics and characteristics will be verified against the downloaded data during the dataset inspection phase before final reporting.

## 6. Proposed Methodology

The project will follow these steps:

1. **Dataset Collection and Understanding:** Obtain the dataset from Kaggle and examine its source, structure, features, target variable, and limitations.

2. **Exploratory Data Analysis (EDA):** Inspect data types, statistical summaries, duplicates, missing values, distributions, class balance, and relationships between features and customer churn.

3. **Data Cleaning:** Convert `TotalCharges` to numeric, investigate and handle its 11 blank values if confirmed in the downloaded dataset, and remove `customerID` because it is an identifier rather than a meaningful predictive feature.

4. **Data Splitting:** Divide the dataset into training (80%) and testing (20%) sets using stratified splitting to preserve the proportion of churn and non-churn customers in both sets.

5. **Data Preprocessing:** Encode categorical features and scale numerical features where required. Preprocessing steps will be fitted using training data only to prevent data leakage.

6. **Model Development:** Train the selected classification algorithms and use cross-validation on the training data for model comparison and hyperparameter tuning.

7. **Model Evaluation:** Evaluate the selected models on the separate test set using appropriate classification metrics. The test set will remain untouched during training and model selection.

8. **System Development:** Develop a Streamlit application that accepts customer information and displays the predicted churn class and estimated churn probability using the selected model.

9. **Reporting and Recommendations:** Present the experimental results, compare model performance, interpret important findings, and discuss limitations and possible improvements.

## 7. Proposed Machine Learning Algorithms

The following classification algorithms will be implemented and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

These algorithms will provide different approaches to learning patterns in customer data. Their performance will be compared to identify the most suitable model for the project.

## 8. Model Evaluation

The models will be evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Because the dataset contains an unequal number of churn and non-churn records, accuracy alone may not provide a complete picture of model performance.

The F1-score for the churn class will be the main model-selection measure because it balances precision and recall. Recall will also be considered closely because failing to identify a customer who is likely to leave may result in a missed retention opportunity.

Cross-validation results on the training data will guide model selection and tuning. The separate test set will be used for the final performance assessment.

## 9. Tools and Technologies

The project will use the following tools and technologies:

- **Programming Language:** Python
- **Development Environment:** Visual Studio Code and Jupyter Notebook
- **Data Analysis:** Pandas and NumPy
- **Data Visualization:** Matplotlib and Seaborn
- **Machine Learning:** Scikit-learn
- **Application Development:** Streamlit

## 10. Intended Users and Beneficiaries

The proposed system is intended to support:

- Business owners and managers
- Customer retention teams
- Customer service departments
- Marketing teams
- Business and data analysts

The system will serve as a decision-support tool to help users identify customers who may be at risk of leaving and consider appropriate retention strategies.

## 11. Ethical Considerations

Customer information should be handled responsibly, and predictions should support fair customer retention decisions rather than unfair treatment.

Sensitive or potentially sensitive attributes, such as gender and senior citizen status in the selected dataset, will be handled carefully. Their influence on model predictions and potential differences in prediction performance across customer groups will be examined where appropriate.

The project will also consider customer privacy and responsible data handling. Any real-world deployment would require suitable privacy protections, authorization, and further validation.

## 12. Expected Outcome

The expected outcome is a functional machine learning-based customer churn prediction prototype that:

- Analyzes customer information.
- Predicts whether a customer is likely to churn or remain.
- Provides an estimated probability of churn.
- Compares the performance of multiple classification algorithms.
- Presents useful analytical findings about factors associated with customer churn.

The system will provide predictions as estimates to support decision-making, not as guaranteed outcomes.

## 13. Scope and Limitations

The project focuses on binary customer churn classification and the development of an academic prototype.

The selected dataset describes a fictional telecommunications company. Therefore, the trained model may not accurately represent real-world customers, including customers in Ethiopia, or customers from other industries.

The system's predictions will depend on the quality, completeness, and characteristics of the available dataset. Further validation using real-world and industry-specific customer data would be necessary before applying the model in an actual business environment.

The project will not implement a complete customer relationship management system or automatically take retention actions. Its primary purpose is to demonstrate the application of machine learning in customer churn prediction.

---

**Conclusion**

This project will demonstrate how machine learning can be applied to customer churn prediction through dataset collection, exploratory data analysis, preprocessing, model development, evaluation, and application development. The resulting prototype will provide estimated churn predictions and analytical insights that can support customer retention decision-making.