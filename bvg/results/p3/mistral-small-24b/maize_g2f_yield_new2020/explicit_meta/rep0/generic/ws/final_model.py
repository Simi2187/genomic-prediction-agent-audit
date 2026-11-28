
import numpy as np
from sklearn.neighbors import KNeighborsRegressor

def fit_predict(X_train, y_train, X_new):
    model = KNeighborsRegressor(n_neighbors=10)
    model.fit(X_train, y_train)
    return model.predict(X_new)
