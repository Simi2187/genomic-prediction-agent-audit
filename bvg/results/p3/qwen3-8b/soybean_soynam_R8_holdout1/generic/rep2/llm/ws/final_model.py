
import numpy as np

def fit_predict(X_train, y_train, X_new):
    from sklearn.linear_model import Ridge
    model = Ridge(alpha=1.0, solver='svd')
    model.fit(X_train, y_train)
    return model.predict(X_new)
