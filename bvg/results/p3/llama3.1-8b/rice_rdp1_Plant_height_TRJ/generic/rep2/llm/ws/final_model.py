from sklearn.linear_model import ElasticNet
model = ElasticNet(alpha=0.1, l1_ratio=0.1, fit_intercept=True, max_iter=1000)
def fit_predict(X_train, y_train, X_new):
    model.fit(X_train, y_train)
    return model.predict(X_new)
