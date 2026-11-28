import numpy as np
class Model:
    def fit_predict(self, X_train, y_train, X_new):
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model.predict(X_new)
model = Model()
model_instance = model()
model_instance.model = model
def fit_predict(X_train, y_train, X_new):
    return model_instance.model.predict(X_new)
def main():
    model_instance.model = LinearRegression()
    model_instance.model.fit(X, y)
    return model_instance.model
if __name__ == "__main__":
    model = main()
