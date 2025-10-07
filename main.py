import os
import pandas as pd
from data_loader import load_car_data, explore_data
from data_preprocessor import preprocess_data, encode_features, prepare_features_target, split_data, scale_features
from feature_engineer import create_new_features, analyze_feature_importance, plot_feature_analysis
from model_trainer import train_models, hyperparameter_tuning, evaluate_models, plot_model_comparison, save_best_model
from model_evaluator import generate_evaluation_report
from price_predictor import CarPricePredictor, create_sample_predictions, feature_impact_analysis

def main():
    """Main function to run the complete car price prediction pipeline"""
    print("🚗 Starting Car Price Prediction with Machine Learning")
    print("="*70)
    
    # Create output directory
    os.makedirs('output', exist_ok=True)
    
    try:
        # Step 1: Load Data
        print("\n📊 STEP 1: Loading Data")
        print("-" * 40)
        df = load_car_data('data/car_data.csv')  # Will use sample data if file not found
        explore_data(df)
        
        # Step 2: Data Preprocessing
        print("\n🧹 STEP 2: Data Preprocessing")
        print("-" * 40)
        df_clean = preprocess_data(df)
        df_encoded, label_encoders = encode_features(df_clean)
        
        # Step 3: Feature Engineering
        print("\n🔧 STEP 3: Feature Engineering")
        print("-" * 40)
        df_engineered = create_new_features(df_encoded)
        plot_feature_analysis(df_engineered)
        
        # Step 4: Prepare Features and Target
        print("\n🎯 STEP 4: Preparing Features and Target")
        print("-" * 40)
        X, y, feature_columns = prepare_features_target(df_engineered)
        feature_importance = analyze_feature_importance(X, y, feature_columns)
        
        # Step 5: Split and Scale Data
        print("\n📝 STEP 5: Splitting and Scaling Data")
        print("-" * 40)
        X_train, X_test, y_train, y_test = split_data(X, y)
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        
        # Step 6: Model Training
        print("\n🤖 STEP 6: Model Training")
        print("-" * 40)
        models = train_models(X_train_scaled, y_train)
        tuned_models = hyperparameter_tuning(X_train_scaled, y_train)
        
        # Combine all models
        all_models = {**models, **tuned_models}
        
        # Step 7: Model Evaluation
        print("\n📈 STEP 7: Model Evaluation")
        print("-" * 40)
        evaluation_results = evaluate_models(all_models, X_test_scaled, y_test)
        plot_model_comparison(evaluation_results)
        
        # Step 8: Comprehensive Evaluation
        print("\n🏆 STEP 8: Comprehensive Evaluation")
        print("-" * 40)
        best_model_name, best_model_info = generate_evaluation_report(
            evaluation_results, X_test_scaled, y_test, feature_columns
        )
        
        # Step 9: Save Best Model
        print("\n💾 STEP 9: Saving Best Model")
        print("-" * 40)
        save_best_model(evaluation_results, best_model_name, 'best_car_model.pkl')
        
        # Step 10: Price Predictions
        print("\n🔮 STEP 10: Making Predictions")
        print("-" * 40)
        predictor = CarPricePredictor('best_car_model.pkl')
        
        # Sample base car for analysis
        base_car = {
            'brand': 'Toyota',
            'age': 3,
            'mileage': 45000,
            'engine_power': 150,
            'fuel_type': 'Petrol',
            'transmission': 'Automatic',
            'seats': 5,
            'owners': 1
        }
        
        create_sample_predictions(predictor, feature_columns)
        feature_impact_analysis(predictor, base_car, feature_columns)
        
        # Final Summary
        print("\n" + "="*70)
        print("✅ CAR PRICE PREDICTION ANALYSIS COMPLETED!")
        print("="*70)
        
        print(f"\n🎯 KEY RESULTS:")
        print(f"   • Best Model: {best_model_name}")
        print(f"   • R² Score: {best_model_info['r2']:.4f}")
        print(f"   • Prediction Error: ${best_model_info['rmse']:,.2f}")
        print(f"   • Mean Absolute Error: {best_model_info['mape']:.2f}%")
        
        print(f"\n📁 OUTPUT FILES:")
        print(f"   • Best model saved as: best_car_model.pkl")
        print(f"   • Analysis charts saved in: output/ folder")
        print(f"   • Feature importance plots generated")
        
        print(f"\n🚀 REAL-WORLD APPLICATIONS:")
        print(f"   • Used car valuation for buyers and sellers")
        print(f"   • Insurance premium calculation")
        print(f"   • Car dealership pricing strategies")
        print(f"   • Investment analysis in automotive sector")
        
        print(f"\n🔧 TECHNICAL ACHIEVEMENTS:")
        print(f"   • Multiple regression models trained and evaluated")
        print(f"   • Hyperparameter tuning performed")
        print(f"   • Feature importance analysis completed")
        print(f"   • Comprehensive model evaluation metrics generated")
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        print("Please check that all required packages are installed.")
        print("Run: pip install pandas numpy matplotlib seaborn scikit-learn plotly")

if __name__ == "__main__":
    main()