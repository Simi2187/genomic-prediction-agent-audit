import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create and fit the model pipeline
    model = make_pipeline(StandardScaler(), KernelRidge(alpha=1.0, kernel='rbf'))
    model.fit(X_train, y_train)

    # Predict on the new data
    return model.predict(X_new)
