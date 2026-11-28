def fit_predict(X_train, y_train, X_new):
    from sklearn.linear_model import Ridge
    model = Ridge(alpha=0.0000000001)
    model.fit(X_train, y_train)
    return model.predict(X_new)