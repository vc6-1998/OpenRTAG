import os
import sys
import argparse
import datetime
import warnings
import subprocess
import time

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.insert(0, root_dir)

# Import Logger class
from logger import Logger
from utils.path import DEFAULT_DATA_ROOT, DEFAULT_LOG_ROOT

def parse_args():
    parser = argparse.ArgumentParser(description='Generate all datasets with optimized parameter handling')
    parser.add_argument('--data_root', type=str, default=str(DEFAULT_DATA_ROOT), help='Dataset root directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    return parser.parse_args()

def main():
    warnings.filterwarnings("ignore")
    args = parse_args()
    
    # Define parameter values for node/edge operations
    # Based on the observation that node_ratio=edge_delete_ratio and modify_ratio=edge_add_ratio
    param_values = [0.2, 0.4, 0.8, 1.0]
    
    # Datasets to generate
    datasets = ['cora', 'citeseer', 'pubmed', 'amazonratings', 'arxiv2023', 'children', 'mental', 'weather', 'youtube', 'bitcoin', 'reddit']
    
    # Calculate total tasks - 16 combinations per dataset (4 node ratios × 4 modify ratios)
    total_combinations = len(param_values) * len(param_values)
    total_tasks = len(datasets) * total_combinations
    completed_tasks = 0
    
    # Get script directory path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Create main log file
    now_time = datetime.datetime.now()
    main_log_dir = os.path.join(str(DEFAULT_LOG_ROOT), "batch_generation")
    if not os.path.exists(main_log_dir):
        os.makedirs(main_log_dir)
    
    main_log_file = os.path.join(main_log_dir, f"batch_generation_{str(now_time).replace(':', '-')}.log")
    
    logger = Logger(main_log_file)
    
    logger.info(f"Batch generation start time: {now_time}")
    logger.info(f"Datasets: {', '.join(datasets)}")
    logger.info(f"Using 16 specific parameter combinations (4 node ratios × 4 modify ratios)")
    
    # Show all parameter combinations that will be used
    logger.info("\nParameter combinations to use:")
    combo_index = 1
    for node_ratio in param_values:
        for modify_ratio in param_values:
            # In this pattern: node_ratio = edge_delete_ratio, modify_ratio = edge_add_ratio
            edge_delete_ratio = node_ratio
            edge_add_ratio = modify_ratio
            
            logger.info(f"{combo_index}. node_ratio={node_ratio}, modify_ratio={modify_ratio}, " +
                     f"edge_delete_ratio={edge_delete_ratio}, edge_add_ratio={edge_add_ratio}")
            combo_index += 1
    
    logger.info(f"\nPlanned to generate {total_tasks} tasks")
    
    # Iterate through all datasets and specific parameter combinations
    for dataset in datasets:
        # Use double loop to generate all 16 combinations
        for node_ratio in param_values:
            for modify_ratio in param_values:
                # In this pattern: node_ratio = edge_delete_ratio, modify_ratio = edge_add_ratio
                edge_delete_ratio = node_ratio
                edge_add_ratio = modify_ratio
                
                start_time = time.time()
                
                # Build command - using the full path to the script
                command = [
                    sys.executable, os.path.join(script_dir, "generate_undesirable_datasets.py"),
                    f"--data_name={dataset}",
                    f"--data_root={args.data_root}",
                    f"--node_ratio={node_ratio}",
                    f"--modify_ratio={modify_ratio}",
                    f"--edge_delete_ratio={edge_delete_ratio}",
                    f"--edge_add_ratio={edge_add_ratio}",
                    f"--seed={args.seed}"
                ]
                
                # Record current task information
                logger.info("\n" + "="*80)
                logger.info(f"Executing task {completed_tasks+1}/{total_tasks}:")
                logger.info(f"Dataset: {dataset}, Node ratio: {node_ratio}, Modify ratio: {modify_ratio}, " + 
                         f"Edge delete ratio: {edge_delete_ratio}, Edge add ratio: {edge_add_ratio}")
                logger.info(f"Command: {' '.join(command)}")
                
                try:
                    # Execute command and capture output
                    process = subprocess.Popen(
                        command, 
                        stdout=subprocess.PIPE, 
                        stderr=subprocess.PIPE,
                        text=True
                    )
                    stdout, stderr = process.communicate()
                    
                    # Check if successful
                    if process.returncode == 0 and "Data augmentation process completed!" in stdout:
                        logger.info("Task completed successfully")
                    else:
                        logger.error("Task execution failed")
                        logger.error("Error output:")
                        logger.error(stderr)
                    
                    elapsed = time.time() - start_time
                    logger.info(f"Task duration: {elapsed:.2f} seconds")
                    
                except Exception as e:
                    logger.error(f"Execution error: {str(e)}")
                
                completed_tasks += 1
                logger.info(f"Overall progress: {completed_tasks}/{total_tasks} ({completed_tasks/total_tasks*100:.2f}%)")
                
                # Avoid high system load, short rest after each task
                time.sleep(1)
    
    # Record completion information
    end_time = datetime.datetime.now()
    logger.info("\n" + "="*80)
    logger.info(f"Batch generation end time: {end_time}")
    logger.info(f"Total duration: {end_time - now_time}")

if __name__ == "__main__":
    main() 
