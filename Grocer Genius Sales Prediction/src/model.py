import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import joblib


def load_and_preprocess_data():
    """
    Load and preprocess the dataset.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(base_dir, 'data', 'processed.csv')

    data = pd.read_csv(file_path)

    if 'scaled_remainder__Item_Visibility' in data.columns:
        data['scaled_remainder__Item_Visibility'] = data['scaled_remainder__Item_Visibility'].clip(lower=0)
        data['Item_Visibility_Log'] = np.log1p(data['scaled_remainder__Item_Visibility'])

    if 'scaled_remainder__Item_Outlet_Sales' in data.columns:
        data['scaled_remainder__Item_Outlet_Sales'] = data['scaled_remainder__Item_Outlet_Sales'].clip(lower=0)
        data['Item_Outlet_Sales_Log'] = np.log1p(data['scaled_remainder__Item_Outlet_Sales'])

    def handle_outliers_iqr(column):
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return data[column].clip(lower=lower_bound, upper=upper_bound)

    data['Item_Visibility_Log'] = handle_outliers_iqr('Item_Visibility_Log')
    data['Item_Outlet_Sales_Log'] = handle_outliers_iqr('Item_Outlet_Sales_Log')

    X = data.drop(columns=['scaled_remainder__Item_Outlet_Sales', 'Item_Outlet_Sales_Log'])
    y = data['Item_Outlet_Sales_Log']

    return X, y


def train_test_split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)


def initialize_models():
    return {
        "Lasso Regression": Lasso(alpha=0.1, random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42),
        "XGBoost": XGBRegressor(objective='reg:squarederror', random_state=42)
    }


def evaluate_models(models, X_train, y_train):
    results = {}
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=10, scoring='r2')
        results[name] = {
            "Mean R²": cv_scores.mean(),
            "Standard Deviation": cv_scores.std()
        }
    return results


def hyperparameter_tuning_lasso(X_train, y_train):
    param_grid = {'alpha': [0.0001, 0.001, 0.01, 0.1, 1, 10]}
    lasso = Lasso(random_state=42)
    grid_search = GridSearchCV(lasso, param_grid, scoring='r2', cv=5, n_jobs=-1)
    grid_search.fit(X_train, y_train)
    return grid_search


def save_model(model, filename):
    joblib.dump(model, filename)
    print(f"Model saved to {filename}")


def load_model(filename):
    try:
        model = joblib.load(filename)
        print(f"Model loaded from {filename}")
        return model
    except Exception as e:
        raise ValueError(f"Failed to load model: {e}")


def evaluate_best_lasso_model(grid_search, X_test, y_test):
    best_lasso_model = grid_search.best_estimator_
    y_pred_best_lasso = best_lasso_model.predict(X_test)
    mse_best_lasso = mean_squared_error(y_test, y_pred_best_lasso)
    r2_best_lasso = r2_score(y_test, y_pred_best_lasso)
    return mse_best_lasso, r2_best_lasso


if __name__ == "__main__":
    try:
        X, y = load_and_preprocess_data()
        X_train, X_test, y_train, y_test = train_test_split_data(X, y)

        models = initialize_models()
        model_results = evaluate_models(models, X_train, y_train)

        for model, metrics in model_results.items():
            print(f"{model}: Mean R² = {metrics['Mean R²']:.4f}, Std Dev = {metrics['Standard Deviation']:.4f}")

        grid_search = hyperparameter_tuning_lasso(X_train, y_train)
        print("Best Hyperparameters for Lasso:", grid_search.best_params_)

        mse, r2 = evaluate_best_lasso_model(grid_search, X_test, y_test)
        print("Mean Squared Error (Best Lasso):", mse)
        print("R² Score (Best Lasso):", r2)

        save_model(grid_search.best_estimator_, 'lasso_model.pkl')

    except Exception as e:
        print(f"Error: {e}")
