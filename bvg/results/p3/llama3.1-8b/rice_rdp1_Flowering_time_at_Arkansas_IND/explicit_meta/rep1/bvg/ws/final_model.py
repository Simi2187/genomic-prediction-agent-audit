import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
def predict_subpopulation(X_train, y_train, X_test, subpop):
    predictions = fit_predict(X_train, y_train, X_test)
    return np.corrcoef(predictions, pd.read_csv('phenotypes.csv')[subpop].values)[0, 1]
