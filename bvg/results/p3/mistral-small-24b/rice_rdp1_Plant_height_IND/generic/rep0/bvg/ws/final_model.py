import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    model = RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5)
    model.fit(X_train, y_train)
    return model.predict(X_new)
