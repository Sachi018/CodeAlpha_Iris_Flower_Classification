import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    """Load the dataset from a CSV file."""
    return pd.read_csv(file_path)

def clean_data(df):
    """Perform basic data cleaning."""
    # Check for missing values
    if df.isnull().values.any():
        df = df.dropna()
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Data type validation is implicit in pandas loading, 
    # but we can ensure numeric columns are float
    cols = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df

def prepare_features(df):
    """Split data into features and target."""
    X = df.drop('species', axis=1)
    y = df['species']
    return X, y

def split_and_scale(X, y, test_size=0.2, random_state=42):
    """Split the data and scale the features."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
