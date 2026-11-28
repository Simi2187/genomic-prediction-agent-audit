
import numpy as np
from sklearn.linear_model import Ridge
from scipy.linalg import svd

def fit_predict(X_train, y_train, X_new):
    # Apply SVD to the genotype matrix
    U, s, Vt = svd(X_train, full_matrices=False)
    Sigma = np.diag(s)
    X_train_svd = U @ Sigma
    X_new_svd = X_new @ Vt.T

    # Fit Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_svd, y_train)

    return model.predict(X_new_svd)
