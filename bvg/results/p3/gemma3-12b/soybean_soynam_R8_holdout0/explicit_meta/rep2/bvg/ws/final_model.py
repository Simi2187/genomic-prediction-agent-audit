
import numpy as np

def fit_predict(X_train, y_train, X_new):
    mean_r8 = np.mean(y_train)
    return np.full(len(X_new), mean_r8)
