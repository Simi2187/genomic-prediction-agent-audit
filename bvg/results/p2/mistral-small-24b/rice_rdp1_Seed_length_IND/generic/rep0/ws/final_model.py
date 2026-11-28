import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create and fit the model pipeline
    model = make_pipeline(StandardScaler(), GradientBoostingRegressor(n_estimators=100, random_state=42))
    model.fit(X_train, y_train)

    # Predict on the new data
    return model.predict(X_new)
