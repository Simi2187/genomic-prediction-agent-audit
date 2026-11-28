import numpy as np
from sklearn.neural_network import MLPRegressor

def fit_predict(X_train, y_train, X_new):
    model = MLPRegressor(hidden_layer_sizes=(50,), max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)