import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import BayesianRidge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Bayesian Ridge regression model and predicts new data.

    Parameters:
    X_train (np.array): Training genotype data (n_samples, n_features)
    y_train (np.array): Training phenotype data (n_samples,)
    X_new (np.array): New genotype data to predict (n_samples, n_features)

    Returns:
    np.array: Predicted phenotypes for the new data
    """
    # Standardize the genotypes using the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Use Bayesian Ridge regression for genomic prediction
    model = BayesianRidge()

    # Fit the model on the training data
    model.fit(X_train_scaled, y_train)

    # Predict new data
    predictions = model.predict(X_new_scaled)

    return predictions
