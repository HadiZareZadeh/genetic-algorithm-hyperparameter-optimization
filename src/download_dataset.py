"""
Script to download and preprocess the Adult Income dataset,
then save it as a pickle file for reuse in notebooks.
"""

import pandas as pd
import pickle
import os
from sklearn.preprocessing import LabelEncoder

def download_and_preprocess_dataset(dataset_path=None):
    """
    Download and preprocess the Adult Income dataset.
    
    Parameters:
    -----------
    dataset_path : str, optional
        Path to save the pickle file. If None, saves to project root.
    
    Returns:
    --------
    dict : Dictionary containing 'X', 'y', and 'label_encoders'
    """
    print("Downloading Adult Income dataset...")
    
    # Download dataset
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    columns = ['age', 'workclass', 'fnlwgt', 'education', 'education-num', 
               'marital-status', 'occupation', 'relationship', 'race', 'sex',
               'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']
    
    df = pd.read_csv(url, names=columns, na_values=' ?', skipinitialspace=True)
    df = df.dropna()
    
    # Create binary target (note: skipinitialspace=True removes leading spaces)
    df['income_binary'] = (df['income'] == '>50K').astype(int)
    
    # Split features and target
    X = df.drop(['income', 'income_binary'], axis=1)
    y = df['income_binary']
    
    # Encode categorical columns
    print("Encoding categorical features...")
    categorical_cols = X.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    print(f"Dataset shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    # Determine save path
    if dataset_path is None:
        # Get project root (parent of src folder)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        dataset_path = os.path.join(project_root, 'adult_income_dataset.pkl')
    
    # Save to pickle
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
