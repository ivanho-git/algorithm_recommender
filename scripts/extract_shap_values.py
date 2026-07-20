import os
import sys
import shap
import pandas as pd
import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'algorithm_recommender')))

from datasets.synthetic_dataset import SyntheticDataset
from datasets.aslib_dataset import ASlibDataset

def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'algorithm_recommender', 'configs', 'dataset.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def run_shap_analysis(domain_name, X, y, feature_names):
    print(f"\\nRunning SHAP extraction for {domain_name}...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Train model exactly as in original experiments
    clf = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight='balanced', random_state=42)
    clf.fit(X, y_encoded)
    
    # Explain the model
    # TreeExplainer is fast for Random Forests
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)
    
    # For multiclass, shap_values is a list of arrays (one per class). 
    # We take the mean absolute SHAP value across all classes and all instances.
    if isinstance(shap_values, list):
        # Average over instances
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    else:
        # Binary or single array output
        # TreeExplainer on RF binary classification usually returns a list of 2 arrays or 1 array.
        if len(shap_values.shape) == 3: # (instances, features, classes)
             mean_abs_shap = np.abs(shap_values).mean(axis=(0, 2))
        else:
             mean_abs_shap = np.abs(shap_values).mean(axis=0)

    # Create summary dataframe
    df_shap = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Abs_SHAP': mean_abs_shap
    })
    
    df_shap = df_shap.sort_values(by='Mean_Abs_SHAP', ascending=False).reset_index(drop=True)
    df_shap['Rank'] = df_shap.index + 1
    
    print(f"Top 3 features for {domain_name}:")
    print(df_shap.head(3))
    
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(out_dir, exist_ok=True)
    df_shap.to_csv(os.path.join(out_dir, f'shap_values_{domain_name}.csv'), index=False)
    
    return df_shap

def main():
    config = load_config()
    aslib = ASlibDataset(config)
    
    # 3. SAT11-HAND
    try:
        X, y, _ = aslib.load('SAT11-HAND')
        run_shap_analysis('SAT11-HAND', X, y, aslib.get_feature_names())
    except Exception as e:
        print(f"Failed to load SAT11-HAND: {e}")
        
    # 4. BNSL-2016
    try:
        X, y, _ = aslib.load('BNSL-2016')
        run_shap_analysis('BNSL-2016', X, y, aslib.get_feature_names())
    except Exception as e:
        print(f"Failed to load BNSL-2016: {e}")

if __name__ == '__main__':
    main()
