
def fit_predict(X_train, y_train, X_new):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    # Standardize the genotype data
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Define and fit the model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    predictions = model.predict(X_new_scaled)

    return predictions
