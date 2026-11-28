import numpy as np
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
def fit_predict(X_train, y_train, X_new):
    global model
    model.fit(X_train, y_train)
    return model.predict(X_new)
final_model = fit_predict
