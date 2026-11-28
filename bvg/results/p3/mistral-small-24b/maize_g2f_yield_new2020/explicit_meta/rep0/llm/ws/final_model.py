
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Perform SVD to reduce dimensionality
    U, s, Vt = np.linalg.svd(X_train, full_matrices=False)
    k = np.sum(s > 1e-5)
    X_train_svd = U[:, :k] @ np.diag(s[:k])
    X_new_svd = X_new @ Vt[:k].T

    # Train a Ridge Regression model on the reduced data
    model = Ridge(alpha=1.0)
    model.fit(X_train_svd, y_train)
    return model.predict(X_new_svd)
