import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    model = make_pipeline(
        StandardScaler(),
        TruncatedSVD(n_components=1000),
        Ridge(alpha=1.0)
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
