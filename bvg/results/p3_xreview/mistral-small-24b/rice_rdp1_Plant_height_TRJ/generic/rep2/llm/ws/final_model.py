
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create a pipeline with standardization and Bayesian Ridge Regression
    model = make_pipeline(
        StandardScaler(with_mean=False),
        BayesianRidge()
    )

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the new data
    return model.predict(X_new)
