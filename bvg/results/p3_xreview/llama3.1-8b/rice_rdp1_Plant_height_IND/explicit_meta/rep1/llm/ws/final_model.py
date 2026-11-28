import numpy as np
import dill
import sklearn
from sklearn.linear_model import Ridge
def fit_predict(X_train, y_train, X_new):
    model = Ridge()
    model.fit(X_train, y_train)
    return model.predict(X_new)
def evaluate(model, X, y):
    y_pred = model.predict(X)
    return np.corrcoef(y, y_pred)[0, 1]
model = dill.dumps(Ridge())
