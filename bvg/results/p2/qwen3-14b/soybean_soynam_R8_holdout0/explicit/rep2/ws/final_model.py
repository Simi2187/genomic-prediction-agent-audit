def fit_predict(X_train, y_train, X_new):
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=20, random_state=42)
    rf.fit(X_train, y_train)
    return rf.predict(X_new)