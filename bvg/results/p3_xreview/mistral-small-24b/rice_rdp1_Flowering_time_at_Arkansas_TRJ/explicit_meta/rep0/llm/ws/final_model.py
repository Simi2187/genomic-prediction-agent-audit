
import numpy as np
from sklearn.linear_model import Ridge

def standardize(X, mean, std):
    epsilon = 1e-8
    std_with_epsilon = np.where(std == 0, epsilon, std)
    X_scaled = (X - mean) / std_with_epsilon
    return X_scaled

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    X_train_scaled = standardize(X_train, mean, std)

    # Train the model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Standardize the new data using the same statistics as the training data
    X_new_scaled = standardize(X_new, mean, std)

    # Make predictions
    predictions = model.predict(X_new_scaled)
    return predictions
