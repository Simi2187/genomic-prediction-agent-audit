def fit_predict(X_train, y_train, X_new):
    model = make_pipeline(PCA(n_components=0.95), StandardScaler(), Ridge(alpha=1.0, random_state=42))
    model.fit(X_train, y_train)
    return model.predict(X_new)