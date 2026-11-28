# Expected accuracy: 0.5281686500212561

import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    # Fit a Ridge regression model with cross-validation
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 100))
    ridge.fit(X_train, y_train)

    # Predict on the new data
    y_pred = ridge.predict(X_new)

    return y_pred
