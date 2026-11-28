
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Perform grid search for alpha
    from sklearn.model_selection import GridSearchCV
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    model = GridSearchCV(Ridge(), param_grid={'alpha': alphas}, cv=5, scoring='r2')
    model.fit(X_train_scaled, y_train)

    # Predict on the new data
    return model.predict(X_new_scaled)
