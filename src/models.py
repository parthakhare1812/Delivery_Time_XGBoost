from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def train_models(X_train, y_train, X_test, y_test):
    """
    Trains and evaluates both Linear Regression and XGBoost.
    """
    results = {}
    
    # 1. Linear Regression (Baseline)
    print("📉 Training Linear Regression (Baseline)...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    results['Linear'] = {
        'MAE': mean_absolute_error(y_test, lr_preds),
        'R2': r2_score(y_test, lr_preds),
        'Preds': lr_preds
    }
    
    # 2. XGBoost (The Challenger)
    print("🚀 Training XGBoost...")
    xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42)
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)
    results['XGBoost'] = {
        'MAE': mean_absolute_error(y_test, xgb_preds),
        'R2': r2_score(y_test, xgb_preds),
        'Preds': xgb_preds,
        'Model': xgb  # Save model for feature importance
    }
    
    return results