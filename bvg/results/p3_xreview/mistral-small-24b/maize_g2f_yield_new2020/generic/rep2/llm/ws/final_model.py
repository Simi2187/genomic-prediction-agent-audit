
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Initialize the pipeline with scaling and Ridge regression
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Make predictions on the new data
    predictions = model.predict(X_new)

    return predictions
