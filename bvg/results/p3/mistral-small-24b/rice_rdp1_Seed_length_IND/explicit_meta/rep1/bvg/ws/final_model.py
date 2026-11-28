import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV

def fit_predict(X_train, y_train, X_new):
    """Fit a ridge regression model with cross-validated alpha parameter
    and predict new samples.

    Parameters:
    X_train : numpy array of shape (n_samples, n_features)
        Training data
    y_train : numpy array of shape (n_samples,)
        Target values
    X_new : numpy array of shape (n_samples, n_features)
        Data to predict

    Returns:
    numpy array of shape (n_samples,)
        Predicted values
    """
    # Create and fit the model
    model = make_pipeline(StandardScaler(),
                         PCA(n_components=0.95),
                         Ridge())
    parameters = {"ridge__alpha": np.logspace(-3, 3, 13)}
    grid_search = GridSearchCV(model, parameters, cv=5, scoring="r2")
    grid_search.fit(X_train, y_train)

    # Make predictions
    return grid_search.predict(X_new)
