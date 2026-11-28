import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
class Model:
	pipeline = RandomForestRegressor()
	scaler = StandardScaler()

def fit_predict(self, X, y):
	self.train(X, y)
	return self.predict(X)

def train(self, X, y):
	self.pipeline.fit(self.scaler.fit_transform(X), y)

def predict(self, X):
	return self.pipeline.predict(self.scaler.transform(X))

model = Model()