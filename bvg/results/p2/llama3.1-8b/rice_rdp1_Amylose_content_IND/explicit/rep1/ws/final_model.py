
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)

def save_model(model):
    import pickle
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

model = fit_predict(X_train, y_train, X_test)
save_model(model)
