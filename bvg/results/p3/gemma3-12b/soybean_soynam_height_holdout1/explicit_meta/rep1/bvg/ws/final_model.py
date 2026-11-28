
import numpy as np
from sklearn.linear_model import Lasso

def fit_predict(X_train, y_train, X_new):
    model = Lasso(alpha=0.001)
    model.fit(X_train, y_train)
    return model.predict(X_new)
