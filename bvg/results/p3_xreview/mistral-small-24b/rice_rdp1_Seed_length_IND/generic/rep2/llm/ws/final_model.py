
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create and fit the model with the best alpha from grid search
    model = make_pipeline(StandardScaler(), PCA(n_components=0.95), Ridge(alpha=100))
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_new)
    return predictions
