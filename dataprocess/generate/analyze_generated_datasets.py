import os
import sys
import argparse
import pandas as pd
import numpy as np
from tabulate import tabulate
import glob
from collections import defaultdict
import yaml

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.insert(0, root_dir)

from utils.path import DEFAULT_DATA_ROOT, REPO_ROOT, resolve_repo_path

def parse_args():
    parser = argparse.ArgumentParser(description='Analyze generated datasets')
    parser.add_argument('--data_root', type=str, default=str(DEFAULT_DATA_ROOT), help='Dataset root directory')
    parser.add_argument('--config', type=str, default=str(REPO_ROOT / 'dataprocess' / 'generate' / 'batch_config.yaml'), 
                        help='Configuration file path for scene and problem definition')
    return parser.parse_args()

def load_config(config_path):
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"Error loading configuration file: {e}")
        return {}

def get_parameter_combinations():
    """Get specific parameter combinations where node_ratio = edge_delete_ratio and modify_ratio = edge_add_ratio"""
    # Define all possible parameter values
    param_values = [0.2, 0.4, 0.8, 1.0]
    
    # Using the pattern where node_ratio = edge_delete_ratio and modify_ratio = edge_add_ratio
    # This creates exactly 16 combinations
    combinations = []
    for node_ratio in param_values:
        for modify_ratio in param_values:
            # Create parameter tuple using the paired pattern
            combinations.append((node_ratio, modify_ratio, node_ratio, modify_ratio))
    
    return len(combinations), combinations

def get_scene_problem_combinations(config=None):
    """Get all scene and problem combinations from config or use defaults"""
    if config is None or not all(key in config for key in ['sparsity', 'noise', 'imbalance']):
        # Default combinations
        scenes_and_problems = [
            ('sparsity', 'structure'),
            ('sparsity', 'label'),
            ('sparsity', 'text_label'),
            ('noise', 'structure'),
            ('noise', 'label'),
            ('noise', 'text_label'),
            ('imbalance', 'structure'),
            ('imbalance', 'label'),
            ('imbalance', 'text')
        ]
    else:
        # Build combinations from config
        scenes_and_problems = []
        for scene in ['sparsity', 'noise', 'imbalance']:
            for problem in config.get(scene, []):
                scenes_and_problems.append((scene, problem))
    
    return len(scenes_and_problems), scenes_and_problems

def analyze_datasets(data_root, config=None):
    """Analyze dataset generation status for combinations of parameters, scenes, and problems"""
    datasets = [
        'cora', 'citeseer', 'pubmed', 'amazonratings', 'arxiv2023', 
        'children', 'history', 'instagram', 'photo', 'reddit', 'wikics'
    ]
    
    # Get parameter combinations count and specific combinations list
    param_count, param_combinations = get_parameter_combinations()
    
    # Get scene and problem combinations
    scene_problem_count, scene_problem_combinations = get_scene_problem_combinations(config)
    
    # Calculate total number of combinations
    total_combinations_per_dataset = param_count * scene_problem_count
    
    # Create results dictionary
    dataset_results = {}
    scene_results = {
        'sparsity': defaultdict(int),
        'noise': defaultdict(int),
        'imbalance': defaultdict(int)
    }
    total_tasks = len(datasets) * total_combinations_per_dataset
    completed_tasks = 0
    
    # Check data generation status for each dataset
    for dataset in datasets:
        dataset_path = os.path.join(data_root, dataset)
        if not os.path.exists(dataset_path):
            dataset_results[dataset] = {
                'total': 0,
                'sparsity': 0,
                'noise': 0,
                'imbalance': 0
            }
            continue
        
        completed_count = 0
        sparsity_count = 0
        noise_count = 0
        imbalance_count = 0
        
        # For each parameter + scene + problem combination, check if generated files exist
        for node_ratio, modify_ratio, edge_delete_ratio, edge_add_ratio in param_combinations:
            for scene, problem in scene_problem_combinations:
                file_exists = False
                
                # Define possible file patterns based on scene and problem
                if scene == 'sparsity':
                    if problem == 'label':
                        file_patterns = [
                            f"processed/sparsity/label/label_mask_{node_ratio}.npy",
                            f"processed/sparsity/label/y_{node_ratio}.npy"
                        ]
                    elif problem == 'structure':
                        file_patterns = [
                            f"processed/sparsity/structure/edge_index_{node_ratio}.npy",
                            f"processed/sparsity/structure/edge_index_sp_{node_ratio}.npy"
                        ]
                    elif problem == 'text':
                        file_patterns = [
                            f"processed/sparsity/text/text_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/sparsity/text/x_text_{node_ratio}_{modify_ratio}.npy"
                        ]
                    elif problem == 'text_label':
                        file_patterns = [
                            f"processed/sparsity/text_label/text_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/sparsity/text_label/label_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/sparsity/text_label/x_text_{node_ratio}_{modify_ratio}.npy",
                            f"processed/sparsity/text_label/y_{node_ratio}_{modify_ratio}.npy"
                        ]
                    else:
                        file_patterns = []
                
                elif scene == 'noise':
                    if problem == 'label':
                        file_patterns = [
                            f"processed/noise/label/label_mask_{node_ratio}.npy",
                            f"processed/noise/label/y_{node_ratio}.npy"
                        ]
                    elif problem == 'structure':
                        file_patterns = [
                            f"processed/noise/structure/edge_index_{node_ratio}.npy",
                            f"processed/noise/structure/edge_index_{modify_ratio}.npy"
                        ]
                    elif problem == 'text':
                        file_patterns = [
                            f"processed/noise/text/text_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/noise/text/x_text_{node_ratio}_{modify_ratio}.npy"
                        ]
                    elif problem == 'text_label':
                        file_patterns = [
                            f"processed/noise/text_label/text_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/noise/text_label/label_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/noise/text_label/x_text_{node_ratio}_{modify_ratio}.npy",
                            f"processed/noise/text_label/y_{node_ratio}_{modify_ratio}.npy"
                        ]
                    else:
                        file_patterns = []
                        
                elif scene == 'imbalance':
                    if problem == 'label':
                        file_patterns = [
                            f"processed/imbalance/label/label_mask_{node_ratio}.npy",
                            f"processed/imbalance/label/y_{node_ratio}.npy"
                        ]
                    elif problem == 'structure':
                        file_patterns = [
                            f"processed/imbalance/structure/edge_index_{node_ratio}_{edge_delete_ratio}_{edge_add_ratio}.npy",
                            f"processed/imbalance/structure/edge_index_{edge_delete_ratio}_{edge_add_ratio}.npy",
                            f"processed/imbalance/structure/edge_index_{edge_delete_ratio}_{edge_add_ratio}_delete_add.npy"
                        ]
                    elif problem == 'text':
                        file_patterns = [
                            f"processed/imbalance/text/text_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/imbalance/text/x_text_{node_ratio}_{modify_ratio}.npy"
                        ]
                    elif problem == 'text_label':
                        file_patterns = [
                            f"processed/imbalance/text_label/text_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/imbalance/text_label/label_mask_{node_ratio}_{modify_ratio}.npy",
                            f"processed/imbalance/text_label/x_text_{node_ratio}_{modify_ratio}.npy",
                            f"processed/imbalance/text_label/y_{node_ratio}_{modify_ratio}.npy"
                        ]
                    else:
                        file_patterns = []
                
                # Check if any of the pattern files exist
                for pattern in file_patterns:
                    full_path = os.path.join(dataset_path, pattern)
                    if os.path.exists(full_path):
                        file_exists = True
                        break
                
                # If file exists, increment the appropriate counters
                if file_exists:
                    completed_count += 1
                    if scene == 'sparsity':
                        sparsity_count += 1
                        scene_results['sparsity'][dataset] += 1
                    elif scene == 'noise':
                        noise_count += 1
                        scene_results['noise'][dataset] += 1
                    elif scene == 'imbalance':
                        imbalance_count += 1
                        scene_results['imbalance'][dataset] += 1
        
        # Store results for this dataset
        dataset_results[dataset] = {
            'total': completed_count,
            'sparsity': sparsity_count,
            'noise': noise_count,
            'imbalance': imbalance_count
        }
        completed_tasks += completed_count
    
    return dataset_results, scene_results, completed_tasks, total_tasks, total_combinations_per_dataset

def main():
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    print(f"Analyzing datasets in {args.data_root}")
    print(f"Using configuration from {args.config}")
    
    # Get scene-problem combinations count
    _, scene_problem_combinations = get_scene_problem_combinations(config)
    # Get parameter combinations count
    param_count, _ = get_parameter_combinations()
    
    total_combinations_per_dataset = param_count * len(scene_problem_combinations)
    print(f"Combinations per dataset: {param_count} parameter combinations × {len(scene_problem_combinations)} scene-problem combinations = {total_combinations_per_dataset}")
    
    # Analyze dataset generation status
    dataset_results, scene_results, completed_tasks, total_tasks, combinations_per_dataset = analyze_datasets(args.data_root, config)
    
    # Print results
    print(f"\nOverall progress: {completed_tasks}/{total_tasks} ({completed_tasks/total_tasks*100:.2f}%)")
    
    # Create results table for datasets
    table_data = []
    
    for dataset, results in dataset_results.items():
        completion_percentage = results['total'] / combinations_per_dataset * 100 if combinations_per_dataset > 0 else 0
        table_data.append([
            dataset, 
            f"{results['total']}/{combinations_per_dataset}", 
            f"{completion_percentage:.2f}%",
            f"{results['sparsity']}/{combinations_per_dataset // 3}",
            f"{results['noise']}/{combinations_per_dataset // 3}",
            f"{results['imbalance']}/{combinations_per_dataset // 3}"
        ])
    
    # Add total row
    total_sparsity = sum(results['sparsity'] for results in dataset_results.values())
    total_noise = sum(results['noise'] for results in dataset_results.values())
    total_imbalance = sum(results['imbalance'] for results in dataset_results.values())
    
    table_data.append([
        "Total", 
        f"{completed_tasks}/{total_tasks}", 
        f"{completed_tasks/total_tasks*100:.2f}%",
        f"{total_sparsity}/{total_tasks // 3}",
        f"{total_noise}/{total_tasks // 3}",
        f"{total_imbalance}/{total_tasks // 3}"
    ])
    
    # Print table
    print("\nDataset Generation Summary:")
    print(tabulate(
        table_data, 
        headers=["Dataset", "Completed/Total", "Completion %", "Sparsity", "Noise", "Imbalance"],
        tablefmt="grid"
    ))
    
    # Print scene-specific summary
    print("\nScene-specific Progress:")
    for scene, dataset_counts in scene_results.items():
        scene_total = sum(dataset_counts.values())
        scene_percentage = scene_total / (total_tasks // 3) * 100
        print(f"{scene.capitalize()}: {scene_total}/{total_tasks // 3} ({scene_percentage:.2f}%)")
    
    # Print detailed scene-problem combinations
    print("\nScene-Problem Combinations:")
    for i, (scene, problem) in enumerate(scene_problem_combinations):
        print(f"{i+1}. {scene}/{problem}")

if __name__ == "__main__":
    main() 