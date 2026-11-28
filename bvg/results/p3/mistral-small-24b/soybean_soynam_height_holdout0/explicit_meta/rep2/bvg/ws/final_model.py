import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Select a subset of markers (first 1000 for simplicity)
    selected_markers = np.random.choice(X_train.shape[1], size=1000, replace=False)
    X_train = X_train[:, selected_markers]
    X_new = X_new[:, selected_markers]

    # Standardize the data
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train Random Forest Regressor model
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)

    # Predict on new data
    y_pred = rf.predict(X_new_scaled)
    return y_pred
