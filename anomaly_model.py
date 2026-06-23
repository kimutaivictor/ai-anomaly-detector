import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self, contamination=0.05):
        """
        contamination: The expected proportion of outliers in the data (e.g., 5%)
        """
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.is_trained = False

    def generate_mock_data(self, num_points=100):
        """Generates normal baseline data with a few random anomalies."""
        np.random.seed(42)
        # Normal data: hovering around 50 (e.g., 50% CPU usage)
        normal_data = np.random.normal(loc=50, scale=5, size=num_points)
        
        # Inject a few blatant anomalies (e.g., sudden spikes to 95% or drops to 5%)
        anomalies = np.array([95.0, 4.0, 98.0])
        all_data = np.concatenate([normal_data, anomalies])
        np.random.shuffle(all_data)
        
        return pd.DataFrame(all_data, columns=['value'])

    def train(self, data_frame):
        """Trains the Isolation Forest model on historical data."""
        # Reshape data for scikit-learn
        X = data_frame[['value']]
        self.model.fit(X)
        self.is_trained = True
        print("AI Model successfully trained on baseline data.")

    def predict_anomaly(self, current_value):
        """
        Takes a single new data point and predicts if it's an anomaly.
        Returns: True if Anomaly, False if Normal
        """
        if not self.is_trained:
            raise Exception("Model must be trained before making predictions!")
            
        # Format the single point into a 2D array for the model
        X_new = np.array([[float(current_value)]])
        
        # Isolation Forest outputs: 1 for normal, -1 for an anomaly
        prediction = self.model.predict(X_new)
        
        return True if prediction[0] == -1 else False

# --- Quick Local Test ---
if __name__ == "__main__":
    # Test to ensure the logic works before tying it to the web app
    detector = AnomalyDetector()
    mock_history = detector.generate_mock_data()
    detector.train(mock_history)
    
    # Test normal value
    print(f"Is 52 an anomaly? {detector.predict_anomaly(52)}") # Expected: False
    # Test extreme value
    print(f"Is 99 an anomaly? {detector.predict_anomaly(99)}") # Expected: True
