import numpy as np

def calculate_kinship_matrix(X):
    \"""Calculate the kinship matrix from the genotype matrix.\"\""
    n_samples = X.shape[0]
    K = (X @ X.T) / (X.shape[1] * 2)  # Scale by the number of markers and ploidy
    np.fill_diagonal(K, 1)  # Diagonal elements should be 1
    return K

class GBLUP:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.effects = None
        self.X_train = None

    def fit(self, X, y):
        self.X_train = X
        K = calculate_kinship_matrix(X)
        self.effects = np.linalg.solve(K + self.alpha * np.eye(K.shape[0]), y)
        return self

    def predict(self, X):
        K = (X @ self.X_train.T) / (self.X_train.shape[1] * 2)
        return K @ self.effects

def fit_predict(X_train, y_train, X_new):
    model = GBLUP(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
