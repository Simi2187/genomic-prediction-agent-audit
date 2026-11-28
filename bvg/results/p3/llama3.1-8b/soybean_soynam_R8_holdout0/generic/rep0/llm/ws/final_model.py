
import numpy as np
from sklearn.svm import SVR

def fit_predict(X_train, y_train, X_new):
    svr = SVR(kernel='rbf', C=1e3, gamma=0.1, epsilon=0.1)
    svr.fit(X_train, y_train)
    return svr.predict(X_new)

def main():
    X_train = np.load('X_train.npy')
    y_train = np.load('y_train.npy')
    X_new = np.load('X_new.npy')
    return fit_predict(X_train, y_train, X_new)

if __name__ == '__main__':
    import sys
    X_new = np.load('X_test.npy')
    sys.stdout.write(str(main()))
