
import numpy as np
import pickle

def fit_predict(X_train, y_train, X_new):
    model = pickle.load(open("final_model.pkl", "rb"))
    model.fit(X_train, y_train)
    return model.predict(X_new)

