
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Base models
    rf = make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=100, random_state=42))
    gb = make_pipeline(StandardScaler(), GradientBoostingRegressor(n_estimators=100, random_state=42))
    svr = make_pipeline(StandardScaler(), SVR(kernel='rbf', C=1.0, epsilon=0.1))

    # Fit base models
    rf.fit(X_train_scaled, y_train)
    gb.fit(X_train_scaled, y_train)
    svr.fit(X_train_scaled, y_train)

    # Meta-model
    meta_model = LinearRegression()
    meta_model.fit(np.column_stack((rf.predict(X_train_scaled), gb.predict(X_train_scaled), svr.predict(X_train_scaled))), y_train)

    # Make predictions on the new data
    return meta_model.predict(np.column_stack((rf.predict(X_new_scaled), gb.predict(X_new_scaled), svr.predict(X_new_scaled))))
