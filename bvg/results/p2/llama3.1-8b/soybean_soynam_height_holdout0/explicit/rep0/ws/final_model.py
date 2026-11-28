import numpy as np
def fit_predict(X_train, y_train, X_new):
    return np.repeat(np.mean(y_train), X_new.shape[0])
