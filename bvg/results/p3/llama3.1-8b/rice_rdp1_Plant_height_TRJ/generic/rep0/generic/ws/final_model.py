import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
def fit_predict(X_train, y_train, X_new):
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    return rf.predict(X_new)
