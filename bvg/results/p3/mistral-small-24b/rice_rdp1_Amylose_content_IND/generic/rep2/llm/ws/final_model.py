import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Initialize the Ridge Regression model
    model = Ridge(alpha=1.0)

    # Fit the model
    model.fit(X_train, y_train)

    # Make predictions
    return model.predict(X_new)
