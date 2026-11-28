from sklearn.linear_model import LinearRegression
model = LinearRegression()
def fit_predict(X_train, y_train, X_new):
    model.fit(X_train, y_train.values.flatten())
    return model.predict(X_new)
