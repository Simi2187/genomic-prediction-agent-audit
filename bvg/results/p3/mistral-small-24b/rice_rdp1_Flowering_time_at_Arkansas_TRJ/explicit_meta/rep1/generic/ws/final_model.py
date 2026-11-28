
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create a pipeline with standardization and Bayesian Ridge
    pipeline = make_pipeline(
        StandardScaler(),
        BayesianRidge()
    )

    # Fit the model
    pipeline.fit(X_train.astype(float), y_train)

    # Make predictions
    return pipeline.predict(X_new.astype(float))
