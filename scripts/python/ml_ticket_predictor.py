import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

class AdvancedTicketPredictor:
    def __init__(self):
        self.model = RandomForestClassifier()
    
    def train(self, data):
        X = data[['processor_gen', 'ram_gb', 'age_months']]
        y = data['had_ticket']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        self.model.fit(X_train, y_train)
        return {'accuracy': self.model.score(X_test, y_test)}
    
    def predict(self, devices):
        return self.model.predict(devices[['processor_gen', 'ram_gb', 'age_months']])

if __name__ == "__main__":
    print("ML Ticket Predictor v1.0")
