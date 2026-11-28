
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    model = Ridge(alpha=10000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
