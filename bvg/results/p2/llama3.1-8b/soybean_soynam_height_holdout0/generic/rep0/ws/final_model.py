import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
class Model:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LinearRegression()
    def fit_predict(self, X_train, y_train, X_new):
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
        return self.model.predict(self.scaler.transform(X_new))
