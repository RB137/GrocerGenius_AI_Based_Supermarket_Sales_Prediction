import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import pickle


def load_data(file_name):
    """
    Load dataset from the `data` directory.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(base_dir, 'data', file_name)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file '{file_name}' does not exist in the 'data' directory.")
    return pd.read_csv(file_path)


def handle_missing_values(df):
    """
    Handle missing values in the dataset.
    """
    df['Outlet_Size'] = df['Outlet_Size'].fillna(df['Outlet_Size'].mode()[0])
    df['Item_Visibility'] = df['Item_Visibility'].replace(0, np.nan).fillna(df['Item_Visibility'].median())
    return df


def feature_engineering(df):
    """
    Add custom features and apply transformations.
    """
    if 'Item_Visibility' in df.columns:
        df['Item_Visibility_Log'] = np.log1p(df['Item_Visibility'])
    if 'Item_Weight' in df.columns and 'Item_MRP' in df.columns:
        df['Weight_to_MRP_Ratio'] = df['Item_Weight'] / df['Item_MRP']
        df['Weight_to_MRP_Ratio'] = df['Weight_to_MRP_Ratio'].replace([np.inf, -np.inf], np.nan).fillna(0)
    return df


def preprocess_data(input_data, training=False, preprocessor=None):
    """
    Preprocess data for training or prediction.
    """
    input_data = handle_missing_values(input_data)
    input_data = feature_engineering(input_data)

    categorical_columns = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier',
                           'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']
    numerical_columns = ['Item_Weight', 'Item_Visibility_Log', 'Item_MRP', 'Weight_to_MRP_Ratio']

    if training:
        if 'Item_Outlet_Sales' not in input_data.columns:
            raise KeyError("The dataset must contain 'Item_Outlet_Sales' for training.")

        y = input_data['Item_Outlet_Sales']
        X = input_data.drop(columns=['Item_Outlet_Sales'])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler())
                ]), numerical_columns),
                ('cat', Pipeline([
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('onehot', OneHotEncoder(sparse_output=False, drop='first'))
                ]), categorical_columns)
            ]
        )

        X_transformed = preprocessor.fit_transform(X)
        return X_transformed, y, preprocessor

    else:
        if preprocessor is None:
            raise ValueError("Preprocessor must be provided for prediction.")

        X_transformed = preprocessor.transform(input_data)
        return X_transformed


def save_processed_data(df, output_file_name):
    """
    Save preprocessed data to a CSV file.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, 'data', output_file_name)
    df.to_csv(output_path, index=False)


if __name__ == "__main__":
    try:
        data = load_data('Train.csv')
        X_train, y_train, preprocessor = preprocess_data(data, training=True)
        print("Training data preprocessed successfully.")

        with open("preprocessor.pkl", "wb") as f:
            pickle.dump(preprocessor, f)

    except Exception as e:
        print(f"Error: {e}")
