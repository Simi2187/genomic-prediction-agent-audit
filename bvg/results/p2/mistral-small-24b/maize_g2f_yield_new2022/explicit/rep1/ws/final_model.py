import numpy as np
from sklearn.linear_model import BayesianRidge

def calculate_grm(genotypes):
    n_individuals = genotypes.shape[0]
    grm = np.zeros((n_individuals, n_individuals))
    for i in range(n_individuals):
        for j in range(n_individuals):
            grm[i, j] = np.sum((genotypes[i] - genotypes[j])**2) / (2 * genotypes.shape[1])
    return grm

def fit_predict(X_train, y_train, X_new):
    grm_train = calculate_grm(X_train)
    model = BayesianRidge(alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6)
    model.fit(grm_train, y_train)
    grm_new = calculate_grm(np.vstack((X_train, X_new)))
    grm_new = grm_new[-X_new.shape[0]:, :X_train.shape[0]]
    return model.predict(grm_new)
