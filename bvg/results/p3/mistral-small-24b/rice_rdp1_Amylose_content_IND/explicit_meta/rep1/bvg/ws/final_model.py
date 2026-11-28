
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create the model pipeline
    model_pipeline = make_pipeline(
        VarianceThreshold(threshold=0.001),
        PCA(n_components=0.98),
        StandardScaler(),
        Ridge(alpha=0.005)
    )

    # Fit and predict
    model_pipeline.fit(X_train, y_train)
    return model_pipeline.predict(X_new)
