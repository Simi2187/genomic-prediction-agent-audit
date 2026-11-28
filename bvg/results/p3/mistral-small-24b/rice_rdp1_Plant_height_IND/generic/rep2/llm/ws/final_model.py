
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

class PopulationAwareScaler(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.scalers = {}
        self.subpop_mapping = None

    def fit(self, X, y=None, subpopulations=None):
        unique_subpops = np.unique(subpopulations)
        self.subpop_mapping = {subpop: i for i, subpop in enumerate(unique_subpops)}
        for subpop in unique_subpops:
            mask = subpopulations == subpop
            self.scalers[subpop] = StandardScaler().fit(X[mask])
        return self

    def transform(self, X, subpopulations=None):
        X_transformed = np.zeros_like(X, dtype=np.float64)
        for subpop, scaler in self.scalers.items():
            mask = subpopulations == subpop
            X_transformed[mask] = scaler.transform(X[mask])
        return X_transformed

def fit_predict(X_train, y_train, X_new):
    # Get subpopulations (assuming they are passed as an additional argument)
    subpopulations_train = X_train[:, -1].astype(int)  # Assuming subpopulations are in last column
    subpopulations_new = X_new[:, -1].astype(int)

    # Remove subpopulation column from features
    X_train_features = X_train[:, :-1]
    X_new_features = X_new[:, :-1]

    # Create and fit the pipeline
    pipeline = Pipeline([
        ('scaler', PopulationAwareScaler()),
        ('regressor', Ridge(alpha=1.0))
    ])

    # Fit the pipeline
    pipeline.fit(X_train_features, y_train, subpopulations_train=subpopulations_train)

    # Predict on the new data
    return pipeline.predict(X_new_features, subpopulations_new=subpopulations_new)
