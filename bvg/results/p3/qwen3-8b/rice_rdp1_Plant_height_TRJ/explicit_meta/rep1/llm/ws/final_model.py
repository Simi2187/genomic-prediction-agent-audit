
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    pipeline = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95),
        RandomForestRegressor(n_estimators=100, random_state=42)
    )
    pipeline.fit(X_train, y_train)
    return pipeline.predict(X_new)
