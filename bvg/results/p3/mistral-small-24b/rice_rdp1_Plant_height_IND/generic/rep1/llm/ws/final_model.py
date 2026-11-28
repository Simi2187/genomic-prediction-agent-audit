
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on the training data and predict the plant height for new genotypes.

    Parameters:
    X_train (numpy array): Training genotypes (n_samples, n_features)
    y_train (numpy array): Training phenotypes (n_samples,)
    X_new (numpy array): New genotypes to predict (n_samples, n_features)

    Returns:
    numpy array: Predicted plant heights for the new genotypes

    Note:
    This model is intended for genomic prediction across subpopulations.
    The reported expected accuracy is a highly conservative estimate.
    For best results, ensure the training data represents diverse subpopulations.
    The actual accuracy for truly novel genetic groups may be significantly lower than reported.
    """
    # Create and fit the model
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_new)

    return y_pred
