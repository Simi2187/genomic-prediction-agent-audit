import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
def fit_predict(X_train, y_train, X_new):
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
def evaluate(X_train, y_train, X_test, y_test):
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    pr = pearsonr(y_test, y_pred)[0]
    return r2, pr
