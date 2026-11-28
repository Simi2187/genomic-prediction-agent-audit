import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
