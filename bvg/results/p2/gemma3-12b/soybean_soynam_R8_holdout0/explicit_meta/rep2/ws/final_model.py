
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
