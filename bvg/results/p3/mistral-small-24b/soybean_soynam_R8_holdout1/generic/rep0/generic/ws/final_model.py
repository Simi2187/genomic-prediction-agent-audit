
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_new):
    # Create a pipeline with standardization and Ridge regression
    pipeline = Pipeline([
        ('scaler', StandardScaler(with_mean=False)),
        ('ridge', Ridge(alpha=100.0))
    ])

    # Fit the pipeline
    pipeline.fit(X_train, y_train)

    # Predict new samples
    return pipeline.predict(X_new)
