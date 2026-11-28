import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from scipy.stats import pearsonr
def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)

def estimate_accuracy(X, y):
    loo = LeaveOneGroupOut()
    accuracy = []
    for train_index, test_index in loo.split(X, y, groups=samples['family']):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy.append(pearsonr(y_test, y_pred)[0])
    return np.mean(accuracy)
