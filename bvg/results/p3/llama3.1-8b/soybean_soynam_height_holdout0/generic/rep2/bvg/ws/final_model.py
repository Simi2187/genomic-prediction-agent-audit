
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV

def fit_predict(X_train, y_train, X_new):
    param_grid = {
        'copy_X': [True, False],
        'fit_intercept': [True, False],
        'positive': [True, False]
    }
    grid_search = GridSearchCV(LinearRegression(), param_grid, cv=5, scoring='r2')
    grid_search.fit(X_train, y_train)
    return grid_search.predict(X_new)
