
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression

def fit_predict(X_train, y_train, X_new):
    # Select top 10,000 features using ANOVA F-value
    selector = SelectKBest(score_func=f_regression, k=10000)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_new_selected = selector.transform(X_new)

    # Standardize the genotype data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_new_scaled = scaler.transform(X_new_selected)

    # Train a Ridge regression model
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)

    # Predict on the new data
    y_pred = ridge.predict(X_new_scaled)
    return y_pred
