import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
import os

def generate_car_data():
    """Generate synthetic car price data with realistic features"""
    print("Generating sample car price data...")
    
    np.random.seed(42)
    n_samples = 2000
    
    # Car brands with different price segments
    brands = ['Toyota', 'Honda', 'Ford', 'BMW', 'Mercedes', 'Audi', 'Hyundai', 'Nissan']
    brand_premium = {
        'Toyota': 1.0, 'Honda': 1.1, 'Ford': 1.0, 'Hyundai': 0.9, 
        'Nissan': 1.0, 'BMW': 1.8, 'Mercedes': 2.0, 'Audi': 1.9
    }
    
    # Fuel types
    fuel_types = ['Petrol', 'Diesel', 'Hybrid', 'Electric']
    fuel_multiplier = {'Petrol': 1.0, 'Diesel': 1.1, 'Hybrid': 1.3, 'Electric': 1.5}
    
    # Transmission types
    transmissions = ['Manual', 'Automatic']
    transmission_effect = {'Manual': 0, 'Automatic': 2000}
    
    data = []
    
    for i in range(n_samples):
        brand = np.random.choice(brands)
        age = np.random.randint(0, 15)  # years
        mileage = np.random.randint(1000, 200000)  # km
        engine_power = np.random.randint(60, 400)  # HP
        fuel_type = np.random.choice(fuel_types)
        transmission = np.random.choice(transmissions)
        seats = np.random.randint(2, 8)
        owners = np.random.randint(1, 5)
        
        # Base price calculation with realistic factors
        base_price = 20000 * brand_premium[brand]
        price = (
            base_price * 
            (1 - age * 0.08) *  # Depreciation
            (1 - mileage/200000 * 0.3) *  # Mileage effect
            (engine_power/150) *  # Engine power effect
            fuel_multiplier[fuel_type] *  # Fuel type effect
            (1 - (owners-1) * 0.05)  # Owner effect
        ) + transmission_effect[transmission]
        
        # Add some noise
        price = price * np.random.uniform(0.9, 1.1)
        price = max(price, 1000)  # Minimum price
        
        data.append({
            'brand': brand,
            'age': age,
            'mileage': mileage,
            'engine_power': engine_power,
            'fuel_type': fuel_type,
            'transmission': transmission,
            'seats': seats,
            'owners': owners,
            'price': round(price, 2)
        })
    
    df = pd.DataFrame(data)
    print(f"Generated {len(df)} car records")
    return df

def load_car_data(file_path=None):
    """Load car data from CSV file or generate sample data"""
    if file_path and os.path.exists(file_path):
        df = pd.read_csv(file_path)
        print(f"Loaded car data from {file_path}")
    else:
        if file_path:
            print(f"File {file_path} not found. Generating sample data.")
        df = generate_car_data()
    
    return df

def explore_data(df):
    """Basic data exploration"""
    print("\n" + "="*50)
    print("DATA EXPLORATION")
    print("="*50)
    
    print(f"Dataset Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nBasic Statistics:\n{df.describe()}")
    
    return df