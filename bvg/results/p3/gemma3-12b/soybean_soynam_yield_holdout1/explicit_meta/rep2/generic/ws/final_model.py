import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

def fit_predict(X_train, y_train, X_new):
    model = Lasso(alpha=0.001, max_iter=1000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
