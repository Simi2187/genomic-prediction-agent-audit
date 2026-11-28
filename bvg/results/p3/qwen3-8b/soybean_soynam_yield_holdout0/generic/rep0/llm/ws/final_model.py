import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    pipeline = make_pipeline(PCA(n_components=0.95), StandardScaler(), Ridge(alpha=1.0, fit_intercept=True))
    pipeline.fit(X_train, y_train)
    return pipeline.predict(X_new)
