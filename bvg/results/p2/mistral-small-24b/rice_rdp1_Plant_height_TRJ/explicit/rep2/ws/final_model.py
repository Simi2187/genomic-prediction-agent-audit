
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create a pipeline with standardization and Gradient Boosting Regression
    model = make_pipeline(StandardScaler(), GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the new data
    predictions = model.predict(X_new)

    return predictions
