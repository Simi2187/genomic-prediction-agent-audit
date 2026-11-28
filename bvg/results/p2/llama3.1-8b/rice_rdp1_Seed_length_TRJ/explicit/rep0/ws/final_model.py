import numpy as np
import pickle
class Model:
    def __init__(self):
        pass
    def fit_predict(self, X_train, y_train, X_new):
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        return model.predict(X_new)
model = Model()
with open('model.pkl', 'wb') as model_f:
    pickle.dump(model, model_f)
import pickle
from final_model import Model
model = pickle.load(open('model.pkl', 'rb'))
def fit_predict(X_train, y_train, X_new):
    return model.fit_predict(X_train, y_train, X_new)