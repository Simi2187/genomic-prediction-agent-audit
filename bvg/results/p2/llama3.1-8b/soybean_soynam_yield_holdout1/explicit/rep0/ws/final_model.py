
import numpy as np

def fit_predict(X_train, y_train, X_new):
    return np.mean(y_train) * np.ones(len(X_new))
