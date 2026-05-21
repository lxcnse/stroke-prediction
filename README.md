# Stroke Prediction Classification Project

Machine Learning project for predicting the risk of stroke based on patient health data.
The project includes data preprocessing, model comparison, hyperparameter tuning, and deployment with Streamlit.

[Demo](https://stroke-prediction-p9fwau7wappu8xnzgwvejlq.streamlit.app/)

## Problem

Stroke is a serious medical condition where early detection is critical.
The goal of this project is to build a classification model that predicts whether a patient is at risk of stroke.


## Dataset
* Source [kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset/data)
* Target variable: `stroke` (0 = no stroke, 1 = stroke)
* The dataset is **highly imbalanced**, which makes the problem more challenging, SMOTE (Synthetic Minority Oversampling Technique) applied

![](./img/target.png)

## Data Preprocessing

* Missing values handling (BMI imputation)
* Feature scaling (StandardScaler for numerical features)
* One-hot encoding for categorical features
* Label encoding `work_type` variable (assigning values relating to potential stress level)

## Models

The following models were implemented and compared:

* Logistic Regression
* Random Forest
* XGBoost


## Evaluation

Models were evaluated using:

* ROC-AUC
* Precision
* Recall
* F1-score
* Confusion Matrix

Due to class imbalance, recall for the positive class (stroke) was prioritized.

##  Results

| Model               | ROC-AUC | Recall | F1   |
| ------------------- | ------- | ------ | ---- |
| Logistic Regression | 0.80    | 0.61   | 0.25 |
| Random Forest       | 0.78    | 0.28   | 0.24 |
| XGBoost             | 0.75    | 0.22   | 0.17 |
### Confusion matrix
![](./img/matrix.png)

 **Best model: Logistic Regression**

Although it has lower accuracy, it achieves significantly higher recall, which is crucial in medical applications.


## Key Insights

* Handling class imbalance is critical
* Accuracy is not a reliable metric in this problem
* Logistic Regression outperformed more complex models
* Threshold tuning can further improve recall



## App (Streamlit)

The project includes a simple web app built with Streamlit.

![](./img/app.png)
### Run locally:

```
streamlit run app/streamlit_app.py
```

---

## Future Improvements

* Threshold optimization (F1 / recall)
* SHAP explainability
* Hyperparameter tuning with RandomizedSearch



## Disclaimer

This project is for educational purposes only and **is not a medical tool**.
