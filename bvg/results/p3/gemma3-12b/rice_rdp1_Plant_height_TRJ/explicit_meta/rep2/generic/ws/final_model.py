
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict

def fit_predict(X_train, y_train, X_new):
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
