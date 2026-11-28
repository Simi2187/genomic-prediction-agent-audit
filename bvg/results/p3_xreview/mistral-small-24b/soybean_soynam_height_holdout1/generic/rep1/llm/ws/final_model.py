
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    # Perform Ridge Regression with cross-validation
    ridge_cv = RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5)
    ridge_cv.fit(X_train, y_train)

    # Predict on the new data
    return ridge_cv.predict(X_new)
