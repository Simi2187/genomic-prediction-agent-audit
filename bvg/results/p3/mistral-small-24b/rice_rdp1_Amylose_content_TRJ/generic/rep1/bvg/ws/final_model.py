
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.validation import FLOAT_DTYPES

class _FinalModel(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.scaler = StandardScaler(with_mean=False)
        self.model = Ridge(alpha=self.alpha)

    def fit(self, X, y):
        X, y = check_X_y(X, y, ensure_2d=False)
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X, ensure_2d=False)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

def fit_predict(X_train, y_train, X_new):
    model = _FinalModel()
    model.fit(X_train, y_train)
    return model.predict(X_new)
