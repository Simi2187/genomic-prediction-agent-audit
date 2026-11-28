
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with cross-validated alpha on X_train, y_train,
    and return predictions for X_new.
    """
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 7), cv=5))
    model.fit(X_train, y_train)
    return model.predict(X_new)
