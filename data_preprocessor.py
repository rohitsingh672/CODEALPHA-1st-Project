import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def preprocess_data(df):
    """Preprocess the car data for machine learning"""
    print("Preprocessing car data...")
    
    df_clean = df.copy()
    
    # Handle missing values
    if df_clean.isnull().sum().sum() > 0:
        print("Handling missing values...")
        # For numerical columns, fill with median
        numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numerical_cols] = df_clean[numerical_cols].fillna(df_clean[numerical_cols].median())
        
        # For categorical columns, fill with mode
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
    
    # Remove duplicates
    initial_size = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    if len(df_clean) < initial_size:
        print(f"Removed {initial_size - len(df_clean)} duplicate records")
    
    # Handle outliers in price (cap at 99th percentile)
    price_q99 = df_clean['price'].quantile(0.99)
    df_clean['price'] = np.where(df_clean['price'] > price_q99, price_q99, df_clean['price'])
    
    print("Data preprocessing completed successfully")
    return df_clean

def encode_features(df):
    """Encode categorical features"""
    df_encoded = df.copy()
    
    # Label encoding for ordinal categories
    label_encoders = {}
    categorical_columns = ['brand', 'fuel_type', 'transmission']
    
    for col in categorical_columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        label_encoders[col] = le
    
    return df_encoded, label_encoders

def prepare_features_target(df):
    """Prepare features and target variable"""
    # Features to use for prediction
    feature_columns = ['brand', 'age', 'mileage', 'engine_power', 'fuel_type', 'transmission', 'seats', 'owners']
    
    X = df[feature_columns]
    y = df['price']
    
    return X, y, feature_columns

def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and testing sets"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test

def scale_features(X_train, X_test):
    """Scale features using StandardScaler"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Features scaled successfully")
    return X_train_scaled, X_test_scaled, scaler