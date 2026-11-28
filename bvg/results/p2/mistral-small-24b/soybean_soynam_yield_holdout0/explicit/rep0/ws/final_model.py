
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    # Calculate the genomic relationship matrix (GRM) for the training data
    n_train = X_train.shape[0]
    I_train = np.eye(n_train)
    K_train = (X_train @ X_train.T) / n_train + 1e-6 * I_train
    K_new = (X_new @ X_train.T) / n_train

    # Fit kernel ridge regression model
    model = KernelRidge(alpha=1.0, kernel='precomputed')
    model.fit(K_train, y_train)
    return model.predict(K_new)
