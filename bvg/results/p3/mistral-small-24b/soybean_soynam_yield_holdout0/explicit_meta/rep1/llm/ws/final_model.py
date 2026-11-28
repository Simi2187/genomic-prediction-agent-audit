
import numpy as np

def fit_predict(X_train, y_train, X_new):
    # Return the mean yield as a baseline prediction
    return np.full(X_new.shape[0], np.mean(y_train))
