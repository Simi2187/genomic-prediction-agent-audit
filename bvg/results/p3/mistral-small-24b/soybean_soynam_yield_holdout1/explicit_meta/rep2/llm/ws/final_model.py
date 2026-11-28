
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    model = make_pipeline(StandardScaler(), BayesianRidge())
    model.fit(X_train, y_train)
    return model.predict(X_new)
