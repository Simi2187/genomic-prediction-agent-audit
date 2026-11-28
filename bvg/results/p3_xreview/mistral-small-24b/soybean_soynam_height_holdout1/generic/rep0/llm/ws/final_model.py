
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    \
    """Fit a Bayesian Ridge model on the training data and predict on new data.\n
    Parameters:\n
    X_train (numpy array): Training genotypes\n
    y_train (numpy array): Training phenotypes\n
    X_new (numpy array): New genotypes to predict\n
    \n
    Returns:\n
    numpy array: Predicted phenotypes for the new genotypes\n
    """
    # Scale the SNP data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit the model
    model = BayesianRidge()
    model.fit(X_train_scaled, y_train)

    return model.predict(X_new_scaled)
