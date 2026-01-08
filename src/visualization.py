import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_performance_comparison(results):
    """Simple bar chart of MAE"""
    maes = {k: v['MAE'] for k, v in results.items()}
    plt.figure(figsize=(8, 5))
    sns.barplot(x=list(maes.keys()), y=list(maes.values()), palette="magma")
    plt.title("Mean Absolute Error: Linear vs XGBoost")
    plt.ylabel("Avg Prediction Error (Minutes)")
    plt.show()

def plot_error_by_hour(X_test, y_test, results):
    """
    Plots the error distribution across different hours of the day.
    This visualizes WHERE the Linear model fails (Rush Hour).
    """
    df_res = X_test.copy()
    df_res['Actual'] = y_test
    df_res['Linear_Error'] = abs(results['Linear']['Preds'] - y_test)
    df_res['XGB_Error'] = abs(results['XGBoost']['Preds'] - y_test)
    
    # Group by Hour to see the 'Rush Hour' spike
    hourly_error = df_res.groupby('Hour')[['Linear_Error', 'XGB_Error']].mean()
    
    plt.figure(figsize=(10, 6))
    plt.plot(hourly_error.index, hourly_error['Linear_Error'], label='Linear Regression Error', linestyle='--', color='red')
    plt.plot(hourly_error.index, hourly_error['XGB_Error'], label='XGBoost Error', linewidth=3, color='green')
    
    plt.axvspan(17, 19, color='orange', alpha=0.2, label='Rush Hour (5-7 PM)')
    plt.title("Error Analysis: Linear Model Struggles During Rush Hour")
    plt.xlabel("Hour of Day (24h)")
    plt.ylabel("Average Error (Minutes)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_feature_importance(model, feature_names):
    """Plots what XGBoost thinks is important"""
    from xgboost import plot_importance
    plt.figure(figsize=(10, 6))
    plot_importance(model, max_num_features=10, height=0.5)
    plt.title("XGBoost Feature Importance")
    plt.show()