import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import joblib

def train_models(X_train, y_train):
    """Train multiple regression models"""
    print("Training multiple regression models...")
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(),
        'Lasso Regression': Lasso(),
        'Random Forest': RandomForestRegressor(random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'Support Vector Regression': SVR()
    }
    
    # Train models and evaluate with cross-validation
    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        
        # Cross-validation scores
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        
        # Train the model
        model.fit(X_train, y_train)
        
        results[name] = {
            'model': model,
            'cv_r2_mean': cv_scores.mean(),
            'cv_r2_std': cv_scores.std()
        }
        
        print(f"  {name} - CV R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    return results

def hyperparameter_tuning(X_train, y_train):
    """Perform hyperparameter tuning for best models"""
    print("\nPerforming hyperparameter tuning...")
    
    param_grids = {
        'Random Forest': {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        },
        'Gradient Boosting': {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5]
        },
        'Ridge Regression': {
            'alpha': [0.1, 1.0, 10.0]
        }
    }
    
    tuned_models = {}
    
    for name, param_grid in param_grids.items():
        print(f"Tuning {name}...")
        
        if name == 'Random Forest':
            base_model = RandomForestRegressor(random_state=42)
        elif name == 'Gradient Boosting':
            base_model = GradientBoostingRegressor(random_state=42)
        elif name == 'Ridge Regression':
            base_model = Ridge()
        else:
            continue
        
        grid_search = GridSearchCV(
            base_model, param_grid, cv=5, scoring='r2', n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        tuned_models[name] = {
            'model': grid_search.best_estimator_,
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_
        }
        
        print(f"  Best parameters: {grid_search.best_params_}")
        print(f"  Best CV score: {grid_search.best_score_:.4f}")
    
    return tuned_models

def evaluate_models(models, X_test, y_test):
    """Evaluate models on test set"""
    print("\nEvaluating models on test set...")
    
    evaluation_results = {}
    
    for name, model_info in models.items():
        model = model_info['model']
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        # Percentage error
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        evaluation_results[name] = {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'rmse': rmse,
            'mape': mape,
            'predictions': y_pred
        }
        
        print(f"\n{name}:")
        print(f"  R²: {r2:.4f}")
        print(f"  RMSE: ${rmse:,.2f}")
        print(f"  MAE: ${mae:,.2f}")
        print(f"  MAPE: {mape:.2f}%")
    
    return evaluation_results

def plot_model_comparison(evaluation_results):
    """Create model comparison visualization"""
    print("Creating model comparison plot...")
    
    models = list(evaluation_results.keys())
    r2_scores = [evaluation_results[model]['r2'] for model in models]
    rmse_scores = [evaluation_results[model]['rmse'] for model in models]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # R² comparison
    bars1 = ax1.bar(models, r2_scores, color='lightblue', alpha=0.7)
    ax1.set_title('Model Comparison - R² Score')
    ax1.set_ylabel('R² Score')
    ax1.set_xticklabels(models, rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, r2_scores):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    # RMSE comparison
    bars2 = ax2.bar(models, rmse_scores, color='lightcoral', alpha=0.7)
    ax2.set_title('Model Comparison - RMSE')
    ax2.set_ylabel('RMSE ($)')
    ax2.set_xticklabels(models, rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars2, rmse_scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                f'${value:,.0f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('output/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def save_best_model(evaluation_results, model_name, filename='best_model.pkl'):
    """Save the best performing model"""
    best_model_info = evaluation_results[model_name]
    best_model = best_model_info['model'] if 'model' in best_model_info else None
    
    if best_model:
        joblib.dump(best_model, filename)
        print(f"\nBest model ({model_name}) saved as {filename}")
    else:
        print("Model object not found for saving")
    
    return best_model_info