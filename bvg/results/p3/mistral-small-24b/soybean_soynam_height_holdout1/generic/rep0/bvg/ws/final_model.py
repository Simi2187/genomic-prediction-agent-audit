
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel

def fit_predict(X_train, y_train, X_new):
    \
    """Fit a Random Forest model on the training data and predict on new data.\n
    Parameters:\n
    X_train (numpy array): Training genotypes\n
    y_train (numpy array): Training phenotypes\n
    X_new (numpy array): New genotypes to predict\n
    \n
    Returns:\n
    numpy array: Predicted phenotypes for the new genotypes\n
    """
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Perform feature selection using a Random Forest model
    feature_selector = SelectFromModel(estimator=RandomForestRegressor(n_estimators=100, random_state=42))
    X_train_selected = feature_selector.fit_transform(X_train_scaled, y_train)
    X_new_selected = feature_selector.transform(X_new_scaled)

    # Train final model
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train_selected, y_train)

    return model.predict(X_new_selected)
