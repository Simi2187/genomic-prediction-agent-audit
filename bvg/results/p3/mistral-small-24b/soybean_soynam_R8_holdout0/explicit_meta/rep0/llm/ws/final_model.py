
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    # Fit the RidgeCV model with same parameters as evaluation
    model = RidgeCV(alphas=np.logspace(-1, 1, 3), cv=3)
    model.fit(X_train, y_train)

    # Predict on new data
    return model.predict(X_new)
