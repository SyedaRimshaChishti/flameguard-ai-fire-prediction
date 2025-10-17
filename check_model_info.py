import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Load the model
try:
    model = joblib.load('flameguard_model.pkl')
    print("Model loaded successfully!")
    print(f"Model type: {type(model)}")
    
    # Check if it's a sklearn model with feature importance
    if hasattr(model, 'feature_importances_'):
        print(f"Number of features: {len(model.feature_importances_)}")
        print("Feature importances available")
    
    # Check if it has score method
    if hasattr(model, 'score'):
        print("Model has scoring capability")
    
    # Try to get model parameters
    if hasattr(model, 'get_params'):
        params = model.get_params()
        print(f"Model parameters: {params}")
    
    print("\nNote: To get accuracy percentage, we need test data.")
    print("The model accuracy depends on the dataset it was trained and tested on.")
    
except Exception as e:
    print(f"Error loading model: {e}")