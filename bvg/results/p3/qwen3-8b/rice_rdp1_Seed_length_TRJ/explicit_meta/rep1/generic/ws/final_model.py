
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    # Split into train and validation
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_split, y_train_split)
    y_pred = model.predict(X_val_split)
    pearson_correlation = pearsonr(y_pred, y_val_split)[0]
    # Return predictions for X_new
    return model.predict(X_new)
