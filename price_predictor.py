import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

class CarPricePredictor:
    def __init__(self, model_path='best_model.pkl'):
        """Initialize the car price predictor"""
        try:
            self.model = joblib.load(model_path)
            self.model_loaded = True
            print(f"Model loaded successfully from {model_path}")
        except:
            self.model = None
            self.model_loaded = False
            print("No pre-trained model found. Please train a model first.")
    
    def predict_price(self, car_features):
        """Predict car price based on features"""
        if not self.model_loaded:
            print("Error: No model loaded for prediction")
            return None
        
        try:
            # Convert features to DataFrame
            feature_df = pd.DataFrame([car_features])
            
            # Make prediction
            predicted_price = self.model.predict(feature_df)[0]
            
            print(f"\n🎯 PRICE PREDICTION RESULT:")
            print(f"   Estimated Car Price: ${predicted_price:,.2f}")
            
            return predicted_price
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None

def create_sample_predictions(predictor, feature_columns):
    """Create sample predictions for demonstration"""
    if not predictor.model_loaded:
        return
    
    print("\n" + "="*50)
    print("SAMPLE PREDICTIONS")
    print("="*50)
    
    sample_cars = [
        {
            'brand': 'Toyota',
            'age': 3,
            'mileage': 45000,
            'engine_power': 150,
            'fuel_type': 'Petrol',
            'transmission': 'Automatic',
            'seats': 5,
            'owners': 1
        },
        {
            'brand': 'BMW',
            'age': 5,
            'mileage': 80000,
            'engine_power': 300,
            'fuel_type': 'Petrol',
            'transmission': 'Automatic',
            'seats': 5,
            'owners': 2
        },
        {
            'brand': 'Honda',
            'age': 1,
            'mileage': 15000,
            'engine_power': 130,
            'fuel_type': 'Hybrid',
            'transmission': 'Automatic',
            'seats': 5,
            'owners': 1
        }
    ]
    
    for i, car in enumerate(sample_cars, 1):
        print(f"\nCar {i}:")
        for feature, value in car.items():
            print(f"   {feature}: {value}")
        
        predicted_price = predictor.predict_price(car)
        if predicted_price:
            print(f"   ✅ Predicted Price: ${predicted_price:,.2f}")

def feature_impact_analysis(predictor, base_features, feature_columns):
    """Analyze how different features impact the price"""
    if not predictor.model_loaded:
        return
    
    print("\n" + "="*50)
    print("FEATURE IMPACT ANALYSIS")
    print("="*50)
    
    # Base prediction
    base_price = predictor.predict_price(base_features)
    
    variations = [
        ('New car (age=0)', {'age': 0}),
        ('High mileage (+50%)', {'mileage': int(base_features['mileage'] * 1.5)}),
        ('More powerful engine (+50HP)', {'engine_power': base_features['engine_power'] + 50}),
        ('Diesel version', {'fuel_type': 'Diesel'}),
        ('Manual transmission', {'transmission': 'Manual'}),
        ('Additional owner', {'owners': base_features['owners'] + 1})
    ]
    
    print(f"\nBase car configuration:")
    for feature, value in base_features.items():
        print(f"   {feature}: {value}")
    print(f"   Base Price: ${base_price:,.2f}")
    
    print(f"\nPrice impact of feature changes:")
    for description, feature_change in variations:
        modified_features = base_features.copy()
        modified_features.update(feature_change)
        
        new_price = predictor.predict_price(modified_features)
        price_change = new_price - base_price
        change_pct = (price_change / base_price) * 100
        
        print(f"\n   {description}:")
        print(f"      New Price: ${new_price:,.2f}")
        print(f"      Change: ${price_change:,.2f} ({change_pct:+.1f}%)")