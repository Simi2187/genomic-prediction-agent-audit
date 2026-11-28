
def fit_predict(X_train, y_train, X_new):
    from sklearn.model_selection import cross_val_score
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
