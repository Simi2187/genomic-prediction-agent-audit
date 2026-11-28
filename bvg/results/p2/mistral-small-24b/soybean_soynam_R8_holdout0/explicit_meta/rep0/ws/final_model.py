
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Fit the Ridge model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    # Predict on new data
    return model.predict(X_new)
