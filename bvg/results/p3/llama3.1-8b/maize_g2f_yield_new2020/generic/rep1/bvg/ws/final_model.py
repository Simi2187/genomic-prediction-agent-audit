import numpy as np
import sklearn.linear_model as linear_model
def fit_predict(X_train, y_train, X_new):
    model = linear_model.Ridge(alpha=1000.000000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
