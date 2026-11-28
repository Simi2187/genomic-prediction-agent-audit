
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def calculate_kinship_matrix(genotypes):
    n_samples = genotypes.shape[0]
    kinship_matrix = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(n_samples):
            if i == j:
                kinship_matrix[i, j] = np.sum((genotypes[i] - 1) ** 2) / (2 * genotypes.shape[1])
            else:
                kinship_matrix[i, j] = np.dot(genotypes[i] - 1, genotypes[j] - 1) / (2 * genotypes.shape[1])
    return kinship_matrix

def fit_predict(X_train, y_train, X_new):
    K = calculate_kinship_matrix(X_train)
    eigenvalues, eigenvectors = np.linalg.eigh(K)
    model = make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=1.0))
    model.fit(eigenvectors, y_train)
    K_new = calculate_kinship_matrix(X_new)
    eigenvalues_new, eigenvectors_new = np.linalg.eigh(K_new)
    n_features = eigenvectors.shape[1]
    if eigenvectors_new.shape[1] < n_features:
        eigenvectors_new = np.hstack([eigenvectors_new, np.zeros((eigenvectors_new.shape[0], n_features - eigenvectors_new.shape[1]))])
    else:
        eigenvectors_new = eigenvectors_new[:, :n_features]
    return model.predict(eigenvectors_new)
