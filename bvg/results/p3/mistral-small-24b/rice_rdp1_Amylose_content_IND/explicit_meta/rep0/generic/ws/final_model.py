import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    # Train Random Forest Regressor model
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Make predictions
    return model.predict(X_new)
