# CN Classification with Machine Learning

This project uses machine learning, especially **CatBoost**, to classify samples into two categories based on their CN value:
- **A**: `CN ≤ 40`
- **B**: `CN > 40`

## Features
- **Preprocessing**: MinMax scaling, SMOTE oversampling for class balance
- **Model**: CatBoostClassifier (with options for XGBoost, LightGBM, RandomForest, SVM, Logistic Regression, MLP)
- **Evaluation**: Confusion matrix, TPR/FPR, ROC AUC score
- **Explainability**: SHAP analysis for feature importance

## Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn catboost xgboost lightgbm shap
