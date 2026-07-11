import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the dataset
df = pd.read_csv('initial_dataset.csv')

# Check basic info
print(df.info())

# Check for missing values
print(df.isnull().sum())

# Summary statistics
print(df.describe())

# Check for duplicate rows
print(df.duplicated().sum())

# Distribution of 'Item_Outlet_Sales'
plt.figure(figsize=(10, 6))
sns.histplot(df['Item_Outlet_Sales'], bins=30, kde=True)
plt.title('Distribution of Item Outlet Sales')
plt.xlabel('Item Outlet Sales')
plt.ylabel('Frequency')
plt.show()

# Correlation matrix (for numeric columns)
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Matrix')
plt.show()

# Countplot for categorical features like 'Item_Fat_Content', 'Outlet_Size'
plt.figure(figsize=(10, 6))
sns.countplot(x='Item_Fat_Content', data=df)
plt.title('Distribution of Item Fat Content')
plt.show()

plt.figure(figsize=(10, 6))
sns.countplot(x='Outlet_Size', data=df)
plt.title('Distribution of Outlet Size')
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Handling missing values by imputing categorical features with the mode and numerical features with the median
df['Outlet_Size'].fillna(df['Outlet_Size'].mode()[0], inplace=True)
df['Item_Visibility'].replace(0, np.nan, inplace=True)
df['Item_Visibility'].fillna(df['Item_Visibility'].median(), inplace=True)

# Feature Engineering: Add custom features like 'Weight_to_MRP_Ratio', 'Sales_to_Age_Ratio'
df['Weight_to_MRP_Ratio'] = df['Item_Weight'] / df['Item_MRP']
df['Sales_to_Age_Ratio'] = df['Item_Outlet_Sales'] / (2024 - df['Outlet_Establishment_Year'])

# One-Hot Encoding for 'Item_Type' and other categorical variables
categorical_columns = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']
numerical_columns = ['Item_Weight', 'Item_Visibility', 'Item_MRP', 'Outlet_Establishment_Year']

# Preprocessing pipeline for numerical and categorical columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numerical_columns),
        
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(sparse=False, drop='first'))
        ]), categorical_columns)
    ])

# Splitting data into features and target variable
X = df.drop('Item_Outlet_Sales', axis=1)
y = df['Item_Outlet_Sales']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
