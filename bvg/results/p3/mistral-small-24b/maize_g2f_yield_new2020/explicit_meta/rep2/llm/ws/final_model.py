
import numpy as np
from sklearn.linear_model import ElasticNet

def robust_scale(X):
    mean = np.zeros(X.shape[1])
    std = np.zeros(X.shape[1])

    for i in range(X.shape[1]):
        col = X[:, i]
        mean[i] = np.mean(col)
        std[i] = np.std(col)

    std = np.maximum(std, 1e-10)
    return (X - mean) / std

def pearson_correlation(y_true, y_pred):
    y_true_centered = y_true - np.mean(y_true)
    y_pred_centered = y_pred - np.mean(y_pred)

    covariance = np.dot(y_true_centered, y_pred_centered)
    var_true = np.dot(y_true_centered, y_true_centered)
    var_pred = np.dot(y_pred_centered, y_pred_centered)

    if var_true == 0 or var_pred == 0:
        return 0.0

    return covariance / np.sqrt(var_true * var_pred)

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new data
    X_train_scaled = robust_scale(X_train)
    X_new_scaled = robust_scale(X_new)

    # Train the ElasticNet model with optimized hyperparameters
    model = ElasticNet(alpha=0.01, l1_ratio=0.3, random_state=42, max_iter=10000)
    model.fit(X_train_scaled, y_train)

    # Predict the new data
    predictions = model.predict(X_new_scaled)
    return predictions
