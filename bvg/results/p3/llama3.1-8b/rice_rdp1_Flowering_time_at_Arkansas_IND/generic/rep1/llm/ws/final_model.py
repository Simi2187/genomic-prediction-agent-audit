import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
class Model:
	pipeline = RandomForestRegressor()

def fit_predict(X_train, y_train, X_new):
	self.pipeline.fit(X_train, y_train)
	return self.pipeline.predict(X_new)

model = Model()