import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
def fit_predict(X_train, y_train, X_new):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
joblib.dump(fit_predict(X_train, y_train, X_test), 'final_model.pkl')
joblib.dump(fit_predict(X_train, y_train, X_test), 'final_model.joblib')
