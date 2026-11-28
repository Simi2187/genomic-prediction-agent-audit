
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel

def fit_predict(X_train, y_train, X_new):
    # Initialize the scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Feature selection
    selector = SelectFromModel(
        RandomForestRegressor(n_estimators=50, random_state=42),
        threshold="median"
    )
    selector.fit(X_train_scaled, y_train)
    X_train_selected = selector.transform(X_train_scaled)
    X_new_selected = selector.transform(X_new_scaled)

    # Final model with reduced complexity
    model = RandomForestRegressor(n_estimators=3, max_depth=2, random_state=42)
    model.fit(X_train_selected, y_train)

    # Make predictions
    predictions = model.predict(X_new_selected)

    return predictions
