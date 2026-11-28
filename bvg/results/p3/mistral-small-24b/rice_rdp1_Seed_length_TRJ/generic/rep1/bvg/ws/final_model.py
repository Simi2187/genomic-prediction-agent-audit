
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

def fit_predict(X_train, y_train, X_new):
    # Fit Gradient Boosting Regressor model
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions on new data
    return model.predict(X_new)
