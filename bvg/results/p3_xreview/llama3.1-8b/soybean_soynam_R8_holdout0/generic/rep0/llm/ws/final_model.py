
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    svr = SVR(kernel='rbf', C=1000, gamma=1)
    svr.fit(X_train_scaled, y_train)
    return svr.predict(X_new)

def main():
    genotypes = np.load('genotypes.npy')
    samples = pd.read_csv('samples.csv')
    phenotypes = pd.read_csv('phenotypes.csv')
    y = phenotypes['R8'].values
    gkf = GroupKFold(n_splits=5)
    for train_index, test_index in gkf.split(genotypes, samples['family'], groups=samples['family']):
        X_train, X_test = genotypes[train_index], genotypes[test_index]
        y_train = y[train_index]
        X_new = X_test
        return fit_predict(X_train, y_train, X_new)

if __name__ == '__main__':
    import sys
    X_new = np.load('X_test.npy')
    sys.stdout.write(str(main()))
