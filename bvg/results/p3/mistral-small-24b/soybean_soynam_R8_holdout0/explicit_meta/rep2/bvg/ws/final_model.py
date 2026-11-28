
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge Regression model on the training data and make predictions on new data.

    Parameters:
    X_train (numpy array): Training genotype matrix
    y_train (numpy array): Training phenotype vector
    X_new (numpy array): New genotype matrix for which to make predictions

    Returns:
    numpy array: Predicted phenotypes for the new genotype matrix
    """
    # Create a pipeline with standardization and RidgeCV
    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error')
    )

    # Train the model on the training data
    model.fit(X_train, y_train)

    # Make predictions on the new data
    y_pred = model.predict(X_new)

    return y_pred
