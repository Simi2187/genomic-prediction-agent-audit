
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Train a Ridge Regression model with the optimal alpha value
    model = Ridge(alpha=100.0)
    model.fit(X_train, y_train)

    # Make predictions on the new data
    return model.predict(X_new)
