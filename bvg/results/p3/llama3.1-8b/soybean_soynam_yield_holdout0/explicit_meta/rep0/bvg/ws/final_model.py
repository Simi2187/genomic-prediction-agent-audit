import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
def fit_predict(X_new, X_train, y_train):
    # Train a Gaussian Process Regressor model on the training data
    model = GaussianProcessRegressor().fit(X_train, y_train)
    # Use the model to predict yield for the new individuals
    return model.predict(X_new)
