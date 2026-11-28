import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    # Train a Random Forest model with reduced complexity
    model = RandomForestRegressor(n_estimators=50, max_depth=5, min_samples_split=10, min_samples_leaf=2, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions on the new data
    return model.predict(X_new)
