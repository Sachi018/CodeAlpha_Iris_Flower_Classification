import pandas as pd
from sklearn.datasets import load_iris
import os

def download_dataset():
    # Load iris dataset from sklearn
    iris = load_iris()
    
    # Create DataFrame
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    
    # Map target numbers to species names
    target_names = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df['species'] = df['species'].map(target_names)
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'iris.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")

if __name__ == "__main__":
    download_dataset()
