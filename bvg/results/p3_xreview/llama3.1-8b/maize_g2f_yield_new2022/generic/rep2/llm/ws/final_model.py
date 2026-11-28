
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    model_lr = LinearRegression()
    model_lr.fit(X_train, y_train)
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
    model_rf.fit(X_train, y_train)
    return model_lr.predict(X_new), model_rf.predict(X_new)
