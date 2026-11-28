
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Add small noise to avoid singular matrix
    X_train += np.random.normal(0, 1e-6, X_train.shape)
    model = Ridge(alpha=1.0, fit_intercept=False)
    model.fit(X_train, y_train)
    return model.predict(X_new)
