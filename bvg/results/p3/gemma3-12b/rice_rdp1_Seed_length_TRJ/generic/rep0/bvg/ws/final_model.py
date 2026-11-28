
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    model = Ridge(alpha=1e-4)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
