import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Define pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LinearRegression())
    ])

    # Fit pipeline to training data
    pipeline.fit(X_train, y_train)

    # Make predictions on new data
    predictions = pipeline.predict(X_new)

    return predictions