import os
import sys
import numpy as np
import scipy.stats as stats
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
import yaml
import json

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'algorithm_recommender')))

from datasets.synthetic_dataset import SyntheticDataset

def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'algorithm_recommender', 'configs', 'dataset.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def run_repeated_cv(domain_name, X, y):
    print(f"Running Repeated CV for {domain_name}...")
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 10 folds, 5 repeats = 50 scores
    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight='balanced', random_state=42)
    
    scores = []
    for i, (train_index, test_index) in enumerate(rskf.split(X, y_encoded)):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y_encoded[train_index], y_encoded[test_index]
        
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        
        score = f1_score(y_test, preds, average='macro', zero_division=0)
        scores.append(score)
        
    scores = np.array(scores)
    mean_score = np.mean(scores)
    std_score = np.std(scores)
    
    print(f"{domain_name} - Mean F1: {mean_score:.4f} ± {std_score:.4f}")
    return scores

def calculate_effect_size_rank_biserial(group1, group2):
    """
    Rank-Biserial Correlation (r) effect size for Mann-Whitney U test.
    Formula: r = 1 - (2U / (n1 * n2))
    where U is the Mann-Whitney U statistic (smallest).
    """
    u_stat, _ = stats.mannwhitneyu(group1, group2, alternative='two-sided')
    n1, n2 = len(group1), len(group2)
    # Calculate U for the other group to find the smaller U
    u_stat2 = n1 * n2 - u_stat
    u_min = min(u_stat, u_stat2)
    
    # Rank-biserial correlation
    r = 1 - (2 * u_min / (n1 * n2))
    return r

def main():
    config = load_config()
    dataset = SyntheticDataset(config)
    
    # Load Sorting (1000 instances)
    X_sorting, y_sorting, _ = dataset.load('sorting')
    # Filter classes < 2
    unique_classes, counts = np.unique(y_sorting, return_counts=True)
    valid_classes = unique_classes[counts >= 2]
    valid_idx = np.isin(y_sorting, valid_classes)
    X_sorting = X_sorting[valid_idx]
    y_sorting = y_sorting[valid_idx]
    
    # Load Array Search (500 instances)
    X_array, y_array, _ = dataset.load('array_search')
    # Filter classes < 2
    unique_classes, counts = np.unique(y_array, return_counts=True)
    valid_classes = unique_classes[counts >= 2]
    valid_idx = np.isin(y_array, valid_classes)
    X_array = X_array[valid_idx]
    y_array = y_array[valid_idx]
    
    scores_sorting = run_repeated_cv('Sorting', X_sorting, y_sorting)
    scores_array = run_repeated_cv('Array Search', X_array, y_array)
    
    # Statistical Test
    # Since the folds come from different dataset sizes (1000 vs 500), 
    # they are independent samples. A paired Wilcoxon test is invalid.
    # We use Mann-Whitney U test (unpaired).
    stat, p_value = stats.mannwhitneyu(scores_array, scores_sorting, alternative='two-sided')
    effect_size = calculate_effect_size_rank_biserial(scores_array, scores_sorting)
    
    print("\n--- Statistical Analysis ---")
    print(f"Mann-Whitney U Test p-value: {p_value:.6e}")
    print(f"Effect Size (Rank-Biserial Correlation): {effect_size:.4f}")
    
    results = {
        'sorting': {'mean': float(np.mean(scores_sorting)), 'std': float(np.std(scores_sorting))},
        'array_search': {'mean': float(np.mean(scores_array)), 'std': float(np.std(scores_array))},
        'p_value': float(p_value),
        'effect_size': float(effect_size)
    }
    
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'repeated_cv_results.json'), 'w') as f:
        json.dump(results, f, indent=4)
        
    print("\nResults saved to results/repeated_cv_results.json")

if __name__ == '__main__':
    main()
