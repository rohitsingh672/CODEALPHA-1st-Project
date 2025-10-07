import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns

def plot_predictions_vs_actual(y_test, y_pred, model_name):
    """Plot predicted vs actual values"""
    plt.figure(figsize=(10, 6))
    
    # Create scatter plot
    plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
    
    # Add perfect prediction line
    max_val = max(y_test.max(), y_pred.max())
    min_val = min(y_test.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    
    plt.xlabel('Actual Price ($)')
    plt.ylabel('Predicted Price ($)')
    plt.title(f'Actual vs Predicted Prices - {model_name}')
    plt.grid(True, alpha=0.3)
    
    # Add metrics to plot
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    plt.text(0.05, 0.95, f'R² = {r2:.3f}\nRMSE = ${rmse:,.0f}', 
             transform=plt.gca().transAxes, bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'output/predictions_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_residuals(y_test, y_pred, model_name):
    """Plot residuals analysis"""
    residuals = y_test - y_pred
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f'Residual Analysis - {model_name}', fontsize=14)
    
    # Residuals vs Predicted
    ax1.scatter(y_pred, residuals, alpha=0.5, color='green')
    ax1.axhline(y=0, color='red', linestyle='--')
    ax1.set_xlabel('Predicted Price ($)')
    ax1.set_ylabel('Residuals ($)')
    ax1.set_title('Residuals vs Predicted')
    ax1.grid(True, alpha=0.3)
    
    # Residuals distribution
    ax2.hist(residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
    ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax2.set_xlabel('Residuals ($)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Residuals Distribution')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'output/residuals_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()

def feature_importance_analysis(model, feature_names, model_name):
    """Analyze and plot feature importance"""
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            print(f"Cannot extract feature importance for {model_name}")
            return
        
        # Create feature importance dataframe
        feature_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Plot feature importance
        plt.figure(figsize=(10, 6))
        bars = plt.barh(feature_imp['feature'], feature_imp['importance'], color='skyblue')
        plt.xlabel('Feature Importance')
        plt.title(f'Feature Importance - {model_name}')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        plt.savefig(f'output/feature_importance_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return feature_imp
        
    except Exception as e:
        print(f"Error in feature importance analysis: {e}")
        return None

def generate_evaluation_report(evaluation_results, X_test, y_test, feature_names):
    """Generate comprehensive evaluation report"""
    print("\n" + "="*60)
    print("COMPREHENSIVE MODEL EVALUATION REPORT")
    print("="*60)
    
    # Find best model
    best_model_name = max(evaluation_results.keys(), 
                         key=lambda x: evaluation_results[x]['r2'])
    best_model_info = evaluation_results[best_model_name]
    
    print(f"\n🏆 BEST PERFORMING MODEL: {best_model_name}")
    print(f"   R² Score: {best_model_info['r2']:.4f}")
    print(f"   RMSE: ${best_model_info['rmse']:,.2f}")
    print(f"   MAE: ${best_model_info['mae']:,.2f}")
    print(f"   MAPE: {best_model_info['mape']:.2f}%")
    
    # Model rankings
    print(f"\n📊 MODEL RANKINGS (by R² Score):")
    ranked_models = sorted(evaluation_results.items(), 
                          key=lambda x: x[1]['r2'], reverse=True)
    
    for rank, (name, metrics) in enumerate(ranked_models, 1):
        print(f"   {rank}. {name}: R² = {metrics['r2']:.4f}, RMSE = ${metrics['rmse']:,.2f}")
    
    # Feature importance for best model
    if 'model' in best_model_info:
        feature_imp = feature_importance_analysis(
            best_model_info['model'], feature_names, best_model_name
        )
        
        if feature_imp is not None:
            print(f"\n🎯 FEATURE IMPORTANCE ({best_model_name}):")
            for _, row in feature_imp.iterrows():
                print(f"   {row['feature']}: {row['importance']:.4f}")
    
    # Generate prediction plots for best model
    plot_predictions_vs_actual(y_test, best_model_info['predictions'], best_model_name)
    plot_residuals(y_test, best_model_info['predictions'], best_model_name)
    
    return best_model_name, best_model_info