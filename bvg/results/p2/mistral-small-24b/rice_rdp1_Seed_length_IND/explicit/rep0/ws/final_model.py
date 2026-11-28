
import numpy as np
from sklearn.svm import SVR

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1  # Avoid division by zero
    X_train_std = (X_train - mean) / std
    X_new_std = (X_new - mean) / std

    # Replace any NaN values with 0
    X_train_std = np.nan_to_num(X_train_std)
    X_new_std = np.nan_to_num(X_new_std)

    # Train the model
    model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
    model.fit(X_train_std, y_train)

    # Make predictions
    return model.predict(X_new_std)
