from src.data_generator import generate_delivery_data
from src.feature_engineering import preprocess_data
from src.models import train_models
from src.visualization import plot_performance_comparison, plot_error_by_hour, plot_feature_importance
from sklearn.model_selection import train_test_split

def main():
    # 1. Generate Data
    print("📦 Generating Synthetic Rush Hour Data...")
    df = generate_delivery_data(n_samples=5000)
    
    # 2. Preprocess
    df_processed = preprocess_data(df)
    
    X = df_processed.drop('Delivery_Time_Min', axis=1)
    y = df_processed['Delivery_Time_Min']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Train & Evaluate
    results = train_models(X_train, y_train, X_test, y_test)
    
    print("\n📊 FINAL RESULTS:")
    print(f"Linear Regression MAE: {results['Linear']['MAE']:.2f} mins")
    print(f"XGBoost MAE:         {results['XGBoost']['MAE']:.2f} mins")
    print(f"Improvement:         {((results['Linear']['MAE'] - results['XGBoost']['MAE']) / results['Linear']['MAE']) * 100:.1f}%")
    
    # 4. Visualize
    
    plot_performance_comparison(results)
    
    # This plot is the 'Money Shot' - it proves XGBoost handles the rush hour spike better
    plot_error_by_hour(X_test, y_test, results)
    
    # Feature Importance
    plot_feature_importance(results['XGBoost']['Model'], X.columns)

if __name__ == "__main__":
    main()