
import numpy as np
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    families = np.unique(X_train[:, 0])
    y_train = y_train[np.isin(X_train[:, 0], families)]
    X_train = X_train[np.isin(X_train[:, 0], families)]
    for family in families:
        family_mask = X_train[:, 0] == family
        X_train_family = X_train[family_mask]
        X_new_family = X_new[X_new[:, 0] == family]
        model = models[family]
        X_train_family = X_train_family[:, 1:]
        X_new_family = X_new_family[:, 1:]
        model.fit(X_train_family, y_train[family_mask])
        y_pred_family = model.predict(X_new_family)
        if family == families[0]:
            y_pred = y_pred_family
        else:
            y_pred = np.concatenate((y_pred, y_pred_family))
    return y_pred
