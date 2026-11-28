
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    # Train the Random Forest Regressor model
    model = RandomForestRegressor(n_estimators=20, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    # Predict the new data
    predictions = model.predict(X_new)
    return predictions
