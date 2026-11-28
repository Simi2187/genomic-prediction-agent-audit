import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

class FinalModel:
    def __init__(self):
        self.model = LinearRegression()
        self.scaler = StandardScaler()

    def fit(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

class Model:
    def __init__(self):
        self.final_model = FinalModel()

    def fit(self, X, y):
        self.final_model.fit(X, y)

    def predict(self, X):
        return self.final_model.predict(X)

final_model = Model()
final_model.fit(X_train, y_train)
def create_final_model():
    final_model = Model()
    final_model.fit(X_train, y_train)
    return final_model
def predict_final_model(X):
    final_model = create_final_model()
    return final_model.predict(X)