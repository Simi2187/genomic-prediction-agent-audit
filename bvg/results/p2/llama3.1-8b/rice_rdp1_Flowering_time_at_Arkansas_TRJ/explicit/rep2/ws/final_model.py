import numpy as np
import pickle

def fit_predict(X_train, y_train, X_new):
    # Train a new model on X_train, y_train
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
