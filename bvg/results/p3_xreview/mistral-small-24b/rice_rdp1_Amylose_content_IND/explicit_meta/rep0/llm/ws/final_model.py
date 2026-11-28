import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Train Ridge Regression model with tuned alpha parameter (mean of best alphas from cross-validation)
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)

    # Make predictions
    return model.predict(X_new)
