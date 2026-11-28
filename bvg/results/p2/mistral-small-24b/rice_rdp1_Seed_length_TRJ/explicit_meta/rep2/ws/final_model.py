
import numpy as np
from sklearn.svm import SVR

def fit_predict(X_train, y_train, X_new):
    model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
    model.fit(X_train, y_train)
    return model.predict(X_new)
