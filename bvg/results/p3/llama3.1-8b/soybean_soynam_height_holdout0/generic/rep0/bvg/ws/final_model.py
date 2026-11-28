import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
class Model:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LinearRegression()
    def fit(self, X_train, y_train):
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
    def predict(self, X_new):
        return self.model.predict(self.scaler.transform(X_new))
    def fit_predict(self, X_train, y_train, X_new):
        self.fit(X_train, y_train)
        return self.predict(X_new)
