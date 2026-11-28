import numpy as np
from sklearn.ensemble import RandomForestRegressor
import pickle
class Model:
    def __init__(self):
        self.model = None
    def load_model(self):
        self.model = pickle.load(open('random_forest_model.pkl', 'rb'))
    def fit_predict(self, X_train, y_train, X_new):
        self.load_model()
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)
    def predict(self, X_new):
        self.load_model()
        return self.model.predict(X_new)
