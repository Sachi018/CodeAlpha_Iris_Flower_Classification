import os
import pandas as pd
from utils import load_model

def predict_species(features):
    """
    Predict the species of an Iris flower based on its features.
    
    Args:
        features (list): [sepal_length, sepal_width, petal_length, petal_width]
    
    Returns:
        tuple: (predicted_species, probability, confidence)
    """
    model_path = os.path.join(os.path.dirname(__file__), '../models/best_model.pkl')
    scaler_path = os.path.join(os.path.dirname(__file__), '../models/scaler.pkl')
    
    model = load_model(model_path)
    scaler = load_model(scaler_path)
    
    # Prepare features for prediction
    cols = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    features_df = pd.DataFrame([features], columns=cols)
    
    # Scale features
    features_scaled = scaler.transform(features_df)
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    
    # Probability
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features_scaled)[0]
        confidence = max(probs) * 100
        prob_dict = dict(zip(model.classes_, probs))
    else:
        confidence = 100.0
        prob_dict = {prediction: 1.0}
        
    return prediction, prob_dict, confidence

if __name__ == "__main__":
    # Test prediction
    test_features = [5.1, 3.5, 1.4, 0.2] # Setosa example
    species, probs, conf = predict_species(test_features)
    print(f"Predicted Species: {species}")
    print(f"Confidence: {conf:.2f}%")
    print(f"Probabilities: {probs}")
