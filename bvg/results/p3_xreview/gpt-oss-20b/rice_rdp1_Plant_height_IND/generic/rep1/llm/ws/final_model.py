import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """Train a ridge regression model and predict plant height for new genotypes.

    Parameters

    ----------

    X_train : numpy.ndarray

        Genotype matrix for training samples (n_samples, n_features).

    y_train : numpy.ndarray

        Phenotype vector for training samples (n_samples,).

    X_new : numpy.ndarray

        Genotype matrix for new samples to predict (n_new, n_features).

    Returns

    -------

    predictions : numpy.ndarray

        Predicted plant height values for X_new (n_new,).

    """

    scaler = StandardScaler()

    X_train_std = scaler.fit_transform(X_train)

    X_new_std = scaler.transform(X_new)


    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]

    ridge = RidgeCV(alphas=alphas, cv=3, scoring='neg_mean_squared_error')

    ridge.fit(X_train_std, y_train)


    predictions = ridge.predict(X_new_std)

    return predictions
