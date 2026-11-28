import numpy as np
import sklearn.ensemble as ensemble
def fit_predict(X_train, y_train, X_new):
    model = ensemble.RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
