import numpy as np
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
def fit_predict(X_train, y_train, X_new):
    model.fit(X_train, y_train)
    return model.predict(X_new)
def evaluate(X_train, y_train, X_test, y_test):
    y_pred = model.predict(X_test)
    return np.mean([np.corrcoef(y_test[i], y_pred[i])[0, 1] for i in range(len(y_test))])
def main():
    return evaluate(X_train, y_train, X_test, y_test)
if __name__ == '__main__':
    print(main())