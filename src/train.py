import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

from preprocess import load_data, clean_data, prepare_features, split_and_scale
from utils import save_model, ensure_dir

def train_models():
    # Load and preprocess
    data_path = os.path.join(os.path.dirname(__file__), '../dataset/iris.csv')
    df = load_data(data_path)
    df = clean_data(df)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
    
    # Save the scaler for later use in prediction
    save_model(scaler, os.path.join(os.path.dirname(__file__), '../models/scaler.pkl'))
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(),
        'Decision Tree': DecisionTreeClassifier(),
        'Random Forest': RandomForestClassifier(),
        'K-Nearest Neighbors': KNeighborsClassifier(),
        'SVM': SVC(probability=True),
        'Gaussian NB': GaussianNB()
    }
    
    results = {}
    best_accuracy = 0
    best_model = None
    best_model_name = ""
    
    ensure_dir(os.path.join(os.path.dirname(__file__), '../outputs/graphs'))
    
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        
        print(f"{name} Accuracy: {acc:.4f}")
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_model_name = name
            
    # Save comparison plot
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(results.keys()), y=list(results.values()))
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), '../outputs/graphs/accuracy_chart.png'))
    
    # Save the best model
    save_model(best_model, os.path.join(os.path.dirname(__file__), '../models/best_model.pkl'))
    print(f"Best Model: {best_model_name} with accuracy {best_accuracy:.4f}")
    
    # Generate Confusion Matrix for the best model
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=best_model.classes_, 
                yticklabels=best_model.classes_)
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(os.path.join(os.path.dirname(__file__), '../outputs/graphs/confusion_matrix.png'))
    
    # Feature importance for Random Forest (if it's the best or just for reference)
    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    plt.figure(figsize=(10, 6))
    importances.sort_values().plot(kind='barh')
    plt.title('Feature Importance (Random Forest)')
    plt.savefig(os.path.join(os.path.dirname(__file__), '../outputs/graphs/feature_importance.png'))

if __name__ == "__main__":
    train_models()
