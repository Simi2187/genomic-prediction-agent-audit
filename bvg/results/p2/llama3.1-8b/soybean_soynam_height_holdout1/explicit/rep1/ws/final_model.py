def fit_predict(X_train, y_train, X_new):
    X_train_tilde = np.copy(X_train)
    np.fill_diagonal(X_train_tilde, 1e-8)
    model = Lasso(alpha=0.1)
    model.fit(X_train_tilde, y_train)
    return model.predict(X_train_tilde)