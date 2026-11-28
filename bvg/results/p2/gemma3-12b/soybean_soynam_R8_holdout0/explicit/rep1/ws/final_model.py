
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    model = Ridge(alpha=0.01)
    model.fit(X_train, y_train)
    return model.predict(X_new)
