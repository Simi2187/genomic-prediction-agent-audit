
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    model = Ridge(alpha=1.0)
    model.coef_ = np.load('model_weights.npy')
    return model.predict(X_new)

def main():
    X_train = np.load('X_train.npy')
    y_train = np.load('y_train.npy')
    X_val = np.load('X_val.npy')
    y_val = np.load('y_val.npy')
    X_new = np.load('X_new.npy')
    y_new = np.load('y_new.npy')

    model = fit_predict(X_train, y_train, X_val)
    print(np.corrcoef(model, y_val)[0, 1])

if __name__ == "__main__":
    main()
