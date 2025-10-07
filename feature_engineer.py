import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

def create_new_features(df):
    """Create new engineered features"""
    print("Creating new features...")
    
    df_engineered = df.copy()
    
    # Feature: Price per horsepower (value for money)
    df_engineered['price_per_hp'] = df_engineered['price'] / df_engineered['engine_power']
    
    # Feature: Mileage per year
    df_engineered['mileage_per_year'] = df_engineered['mileage'] / (df_engineered['age'] + 1)
    
    # Feature: Car category based on engine power
    df_engineered['car_category'] = pd.cut(
        df_engineered['engine_power'],
        bins=[0, 100, 150, 200, 300, 500],
        labels=['Economy', 'Compact', 'Mid-size', 'Performance', 'Luxury']
    )
    
    # Feature: Depreciation score (lower is better)
    df_engineered['depreciation_score'] = (df_engineered['age'] * 0.1 + 
                                          df_engineered['mileage'] / 100000 * 0.3 +
                                          df_engineered['owners'] * 0.1)
    
    print("New features created successfully")
    return df_engineered

def analyze_feature_importance(X, y, feature_names):
    """Analyze feature importance using different methods"""
    print("\nAnalyzing feature importance...")
    
    # Using correlation
    correlation_with_target = pd.DataFrame({
        'feature': feature_names,
        'correlation': [np.corrcoef(X[col], y)[0, 1] for col in feature_names]
    }).sort_values('correlation', key=abs, ascending=False)
    
    print("Feature correlations with target:")
    print(correlation_with_target)
    
    return correlation_with_target

def plot_feature_analysis(df, target_col='price'):
    """Create feature analysis visualizations"""
    print("Creating feature analysis plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Car Price Feature Analysis', fontsize=16, fontweight='bold')
    
    # 1. Price distribution
    axes[0, 0].hist(df[target_col], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Price Distribution')
    axes[0, 0].set_xlabel('Price ($)')
    axes[0, 0].set_ylabel('Frequency')
    
    # 2. Price vs Age
    axes[0, 1].scatter(df['age'], df[target_col], alpha=0.5, color='red')
    axes[0, 1].set_title('Price vs Age')
    axes[0, 1].set_xlabel('Age (years)')
    axes[0, 1].set_ylabel('Price ($)')
    
    # 3. Price vs Mileage
    axes[0, 2].scatter(df['mileage'], df[target_col], alpha=0.5, color='green')
    axes[0, 2].set_title('Price vs Mileage')
    axes[0, 2].set_xlabel('Mileage (km)')
    axes[0, 2].set_ylabel('Price ($)')
    
    # 4. Price vs Engine Power
    axes[1, 0].scatter(df['engine_power'], df[target_col], alpha=0.5, color='purple')
    axes[1, 0].set_title('Price vs Engine Power')
    axes[1, 0].set_xlabel('Engine Power (HP)')
    axes[1, 0].set_ylabel('Price ($)')
    
    # 5. Average price by brand
    brand_avg = df.groupby('brand')['price'].mean().sort_values(ascending=False)
    axes[1, 1].bar(range(len(brand_avg)), brand_avg.values, color='orange', alpha=0.7)
    axes[1, 1].set_title('Average Price by Brand')
    axes[1, 1].set_xlabel('Brand')
    axes[1, 1].set_ylabel('Average Price ($)')
    axes[1, 1].set_xticks(range(len(brand_avg)))
    axes[1, 1].set_xticklabels(brand_avg.index, rotation=45)
    
    # 6. Correlation heatmap
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numerical_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1, 2])
    axes[1, 2].set_title('Feature Correlation Heatmap')
    
    plt.tight_layout()
    plt.savefig('output/feature_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig