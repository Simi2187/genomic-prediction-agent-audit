def fit_predict(X_train, y_train, X_new):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestRegressor

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_new_pca = pca.transform(X_new_scaled)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_pca, y_train)

    return model.predict(X_new_pca)