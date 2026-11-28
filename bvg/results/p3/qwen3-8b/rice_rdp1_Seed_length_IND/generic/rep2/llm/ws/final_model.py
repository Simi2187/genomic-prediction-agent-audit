
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Create a pipeline with StandardScaler, PCA, and RandomForest
    model = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95),
        RandomForestRegressor(n_estimators=100, random_state=42)
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
