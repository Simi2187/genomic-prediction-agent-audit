
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and fit the ridge regression model with hyperparameter tuning
    param_grid = {'alpha': [0.1, 1.0, 10.0, 100.0]}
    model = GridSearchCV(Ridge(), param_grid, cv=3, scoring='r2')
    model.fit(X_train_scaled, y_train)

    # Make predictions
    return model.predict(X_new_scaled)
