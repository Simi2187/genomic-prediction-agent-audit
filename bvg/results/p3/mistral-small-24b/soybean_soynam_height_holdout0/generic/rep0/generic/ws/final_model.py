
from sklearn.linear_model import Ridge
import numpy as np

def fit_predict(X_train, y_train, X_new):
    # Center the training phenotypes
    y_train_centered = y_train - np.mean(y_train)

    # Fit the Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train_centered)

    # Predict on new data
    y_pred_centered = model.predict(X_new)

    # Recenter the predictions to the original scale
    y_pred = y_pred_centered + np.mean(y_train)

    return y_pred
