
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

def fit_predict(X_train, y_train, X_new):
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95)),
        ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline.predict(X_new)
