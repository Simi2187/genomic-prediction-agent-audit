import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data
    X_train_std = (X_train - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)
    X_new_std = (X_new - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)

    # Perform Ridge Regression with cross-validation
    ridge_cv = RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5)
    ridge_cv.fit(X_train_std, y_train)

    # Predict on the new data
    return ridge_cv.predict(X_new_std)
