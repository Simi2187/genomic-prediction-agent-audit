import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

class Model:
	pipeline = RandomForestRegressor()
	scaler = StandardScaler()

def fit(self, X, y):
	X_scaled = scaler.fit_transform(X)
	pipeline.fit(X_scaled, y)

def predict(self, X):
	X_scaled = scaler.transform(X)
	return pipeline.predict(X_scaled)

def fit_predict(self, X, y):
	return self.fit(X, y), self.predict(X)

def fit_transform(self, X, y):
	X_scaled = scaler.fit_transform(X)
	pipeline.fit(X_scaled, y)
	return X_scaled

def transform(self, X):
	X_scaled = scaler.transform(X)
	return X_scaled

model = Model()