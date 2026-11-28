
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    model = Ridge(alpha=10.0, solver='sag', max_iter=1000, tol=1e-4)
    model.fit(X_train, y_train)
    return model.predict(X_new)
