"""
Download and preprocess Adult Income dataset.

Saves as pickle so we don't have to download every time.
"""

import pandas as pd
import pickle
import os
from sklearn.preprocessing import LabelEncoder

def download_and_preprocess_dataset(dataset_path=None):
    """
    Download Adult Income dataset and prep it for ML.
    
    Returns dict with X, y, and encoders.
    """
    print("Downloading Adult Income dataset...")
    
    # UCI ML repo
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    columns = ['age', 'workclass', 'fnlwgt', 'education', 'education-num', 
               'marital-status', 'occupation', 'relationship', 'race', 'sex',
               'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']
    
    df = pd.read_csv(url, names=columns, na_values=' ?', skipinitialspace=True)
    df = df.dropna()
    
    # Binary classification: >50K or not
    df['income_binary'] = (df['income'] == '>50K').astype(int)
    
    # Separate features and target
    X = df.drop(['income', 'income_binary'], axis=1)
    y = df['income_binary']
    
    # Encode categoricals to numbers
    print("Encoding categorical features...")
    categorical_cols = X.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    print(f"Dataset shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    # Save path
    if dataset_path is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        dataset_path = os.path.join(project_root, 'adult_income_dataset.pkl')
    
    # Save for later
    with open(dataset_path, 'wb') as f:
        pickle.dump({
            'X': X,
            'y': y,
            'label_encoders': label_encoders
        }, f)
    
    print(f"\nDataset saved to '{dataset_path}'")
    return {'X': X, 'y': y, 'label_encoders': label_encoders}

if __name__ == '__main__':
    download_and_preprocess_dataset()
