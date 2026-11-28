
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Create a pipeline with standardization, PCA, and Ridge regression
    pipeline = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95),
        Ridge(alpha=1.0, random_state=42)
    )
    
    # Train the pipeline
    pipeline.fit(X_train, y_train)
    
    # Predict on new data
    return pipeline.predict(X_new)
