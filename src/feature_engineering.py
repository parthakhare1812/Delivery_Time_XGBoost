import pandas as pd

def preprocess_data(df):
    """
    One-Hot Encodes categorical features for machine learning.
    """
    # One-Hot Encoding for categorical variables
    df_processed = pd.get_dummies(df, columns=['Vehicle', 'Weather'], drop_first=True)
    
    return df_processed