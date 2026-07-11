#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor

# Load the dataset
data = pd.read_csv(r"C:\Users\RAMESWAR BISOYI\Downloads\processed.csv")

# Data Preprocessing
data['scaled_remainder__Item_Visibility'] = data['scaled_remainder__Item_Visibility'].clip(lower=0)
data['scaled_remainder__Item_Outlet_Sales'] = data['scaled_remainder__Item_Outlet_Sales'].clip(lower=0)

# Apply log transformation
data['Item_Visibility_Log'] = np.log1p(data['scaled_remainder__Item_Visibility'])
data['Item_Outlet_Sales_Log'] = np.log1p(data['scaled_remainder__Item_Outlet_Sales'])

# Handle outliers using IQR
def handle_outliers_iqr(column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return data[column].clip(lower=lower_bound, upper=upper_bound)

# Apply IQR outlier handling
data['Item_Visibility_Log'] = handle_outliers_iqr('Item_Visibility_Log')
data['Item_Outlet_Sales_Log'] = handle_outliers_iqr('Item_Outlet_Sales_Log')

# Splitting features and target variable
X = data.drop(columns=['scaled_remainder__Item_Outlet_Sales', 'Item_Outlet_Sales_Log'])
y = data['Item_Outlet_Sales_Log']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

# Train a Random Forest model to get feature importances
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Get feature importances and select top 10 features
importances = rf.feature_importances_
important_features = X.columns[np.argsort(importances)[-10:]]  # Select top 10 features

# Reducing X to only important features
X_train_important = X_train[important_features]
X_test_important = X_test[important_features]

# Initialize models with default parameters
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0, random_state=42),
    "Lasso Regression": Lasso(alpha=0.1, random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "XGBoost": XGBRegressor(objective='reg:squarederror', random_state=42)
}

# Define parameter grids for hyperparameter tuning
param_grids = {
    "Random Forest": {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    "XGBoost": {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7, 10],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0]
    }
}

# Function to evaluate models using cross-validation and hyperparameter tuning
def evaluate_models(models, param_grids, X, y):
    results = {}
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        # Perform grid search for models with parameter grids
        if name in param_grids:
            grid_search = GridSearchCV(model, param_grids[name], cv=10, scoring='r2', n_jobs=-1)
            grid_search.fit(X, y)
            best_model = grid_search.best_estimator_
            cv_scores = cross_val_score(best_model, X, y, cv=10, scoring='r2')
            print(f"Best parameters for {name}: {grid_search.best_params_}")
        else:
            # Use cross-validation with default parameters
            cv_scores = cross_val_score(model, X, y, cv=10, scoring='r2')
        
        results[name] = {
            "Mean R²": cv_scores.mean(),
            "Standard Deviation": cv_scores.std()
        }
    return results

# Evaluate all models on the important features
model_results = evaluate_models(models, param_grids, X_train_important, y_train)

# Display results
for model, metrics in model_results.items():
    print(f"{model}: Mean R² = {metrics['Mean R²']:.4f}, Std Dev = {metrics['Standard Deviation']:.4f}")

# Choose the best model based on the highest mean R² score
best_model_name = max(model_results, key=lambda x: model_results[x]["Mean R²"])
print(f"\nBest Model: {best_model_name}")

# Hyperparameter tuning for Lasso Regression
param_grid = {
    'alpha': [0.0001, 0.001, 0.01, 0.1, 1, 10],
    'max_iter': [1000, 5000, 10000],
    'tol': [0.0001, 0.001, 0.01]
}

lasso = Lasso(random_state=42, max_iter=10000)

grid_search = GridSearchCV(
    estimator=lasso,
    param_grid=param_grid,
    scoring='r2',
    cv=5,
    n_jobs=-1
)

grid_search.fit(X_train_important, y_train)

# Get the best Lasso model and parameters
best_lasso_model = grid_search.best_estimator_
best_params = grid_search.best_params_

# Evaluate the best Lasso model on the test set
y_pred_best_lasso = best_lasso_model.predict(X_test_important)
mse_best_lasso = mean_squared_error(y_test, y_pred_best_lasso)
r2_best_lasso = r2_score(y_test, y_pred_best_lasso)

# Output the results
print("Best Hyperparameters for Lasso:", best_params)
print("Mean Squared Error (Best Lasso):", mse_best_lasso)
print("R² Score (Best Lasso):", r2_best_lasso)
