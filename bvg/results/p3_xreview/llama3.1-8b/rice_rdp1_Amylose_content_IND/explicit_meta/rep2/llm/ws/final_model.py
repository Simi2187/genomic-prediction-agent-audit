import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

class FinalModel:
    def __init__(self):
        self.model = Ridge(alpha=1.0)
    def fit_predict(self, X_train, y_train, X_new, groups):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_new_scaled = scaler.transform(X_new)
        loo = LeaveOneGroupOut()
        y_pred = np.zeros(X_new.shape[0])
        for train_index, test_index in loo.split(X_train_scaled, y_train, groups=groups):
            X_train_loop, X_new_loop = X_train_scaled[train_index], X_new_scaled[test_index]
            y_train_loop = y_train[train_index]
            self.model.fit(X_train_loop, y_train_loop)
            y_pred[test_index] = self.model.predict(X_new_loop)
        return y_pred
