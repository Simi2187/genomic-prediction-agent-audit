def fit_predict(X_train, y_train, X_new):
    from sklearn.linear_model import Ridge
    model = Ridge(alpha=83.02175681319753)
    model.fit(X_train, y_train)
    return model.predict(X_new)