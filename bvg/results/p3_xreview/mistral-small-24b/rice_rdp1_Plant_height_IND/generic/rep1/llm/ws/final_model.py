
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    \"\"\"

    Train a Ridge regression model with PCA dimensionality reduction on the training data and predict the plant height for new genotypes.

    \n
    Parameters:

    X_train (numpy array): Training genotypes (n_samples, n_features)

    y_train (numpy array): Training phenotypes (n_samples,)

    X_new (numpy array): New genotypes to predict (n_samples, n_features)

    \n
    Returns:

    numpy array: Predicted plant heights for the new genotypes

    \"\"\"

    # Create and fit the model with PCA dimensionality reduction and the best alpha parameter

    model = make_pipeline(

        StandardScaler(),

        PCA(n_components=0.95),

        Ridge(alpha=10.0)

    )

    model.fit(X_train, y_train)

    \n
    # Make predictions

    y_pred = model.predict(X_new)

    \n
    return y_pred
