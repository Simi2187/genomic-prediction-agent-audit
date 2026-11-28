
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data without centering
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit Ridge Regression model with optimized alpha
    alphas = [0.1, 1.0, 10.0, 100.0]
    best_alpha = 10.0
    best_score = -np.inf

    for alpha in alphas:
        model = Ridge(alpha=alpha)
        model.fit(X_train_scaled, y_train)
        score = model.score(X_train_scaled, y_train)
        if score > best_score:
            best_score = score
            best_alpha = alpha

    model = Ridge(alpha=best_alpha)
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_new_scaled)
    return y_pred
