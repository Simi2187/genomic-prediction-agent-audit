import numpy as np
from sklearn.linear_model import LinearRegression
class FinalModel:
    def fit_predict(self, X_train, y_train, X_new):
        self = LinearRegression()
        self.fit(X_train, y_train)
        return self.predict(X_new)
