import os
import sys
import argparse
import datetime
import warnings
import subprocess
import time
import yaml
import signal
import json
import shutil
import tempfile
from itertools import product

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.insert(0, root_dir)

# import Logger
from logger import Logger
from utils.path import DEFAULT_DATA_ROOT, DEFAULT_LOG_ROOT, REPO_ROOT, resolve_repo_path

def parse_args():
    parser = argparse.ArgumentParser(description='Generate custom dataset combinations with optimized parameter handling')
    parser.add_argument('--config', type=str, default=str(REPO_ROOT / 'dataprocess' / 'generate' / 'batch_config.yaml'), 
                       help='Configuration file path')
    parser.add_argument('--data_root', type=str, default=str(DEFAULT_DATA_ROOT), help='Dataset root directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--custom', action='store_true', help='Generate custom datasets')
    parser.add_argument('--node_ratio', type=float, default=0.2, help='Node ratio for data generation')
    parser.add_argument('--modify_ratio', type=float, default=0.2, help='Modification ratio for data generation')
    parser.add_argument('--edge_delete_ratio', type=float, default=0.2, help='Edge deletion ratio for data generation')
    parser.add_argument('--edge_add_ratio', type=float, default=0.2, help='Edge addition ratio for data generation')
    return parser.parse_args()

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def get_scene_problem_combinations(config):
    """Get all scene and problem combinations from config"""
    scenes_and_problems = []
    
    # Get specific scenes and problems from config
    scenes = ['sparsity', 'noise', 'imbalance']
    for scene in scenes:
        if scene in config and config[scene] is not None:  # Check if the scene exists and is not None
            problems = config[scene]
            if problems:  # Ensure problems is not empty
                for problem in problems:
                    scenes_and_problems.append((scene, problem))
    
    # only return the found scene and problem combinations, not the default values
    return scenes_and_problems

def main():
    warnings.filterwarnings("ignore")
    
    # Add signal handling for graceful termination
    def signal_handler(sig, frame):
        print("\n\nBatch processing task interrupted by user! Recording status and exiting...")
        
        # Create an interruption log
        log_dir = os.path.join(str(DEFAULT_LOG_ROOT), "custom_generation")
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
            
        interrupt_log = os.path.join(log_dir, f"custom_generation_interrupted_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
        with open(interrupt_log, 'w') as f:
            f.write(f"Batch processing task interrupted at {datetime.datetime.now()}\n")
            
        # Terminate all child processes
        try:
            os.killpg(os.getpgid(0), signal.SIGTERM)
        except Exception as e:
            print(f"Error terminating child processes: {e}")
            
        sys.exit(0)
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    args = parse_args()
    args.config = str(resolve_repo_path(args.config))
    
    if not args.custom:
        print("Please use --custom flag to generate custom datasets")
        return

    try:
        # Load configuration
        config = load_config(args.config)
        
        # Get parameters from config
        datasets = config.get('datasets', [])
        if not datasets:
            print("Error: No datasets specified in configuration file, will not generate any files")
            return
            
        # Get parameter values
        node_ratios = config.get('node_ratios', [0.2, 0.4, 0.8, 1.0])
        if not node_ratios:
            print("Error: No node_ratios specified in configuration file, will not generate any files")
            return
            
        modify_ratios = config.get('modify_ratios', [0.2, 0.4, 0.8, 1.0])
        if not modify_ratios:
            print("Error: No modify_ratios specified in configuration file, will not generate any files")
            return
        
        # Get scene and problem combinations
        scene_problem_combinations = get_scene_problem_combinations(config)
        if not scene_problem_combinations:
            print("Error: All scenes and problems are commented out, will not generate any files")
            return
        
        # Calculate total number of tasks
        total_combinations = len(node_ratios) * len(modify_ratios)
        total_tasks = len(datasets) * total_combinations
        completed_tasks = 0
        
        # Get script directory path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Create main log file
        now_time = datetime.datetime.now()
        main_log_dir = os.path.join(str(DEFAULT_LOG_ROOT), "custom_generation")
        if not os.path.exists(main_log_dir):
            os.makedirs(main_log_dir)
        
        main_log_file = os.path.join(main_log_dir, f"custom_generation_{str(now_time).replace(':', '-')}.log")
        logger = Logger(main_log_file)
        
        logger.info(f"Custom batch generation start time: {now_time}")
        logger.info(f"Configuration: {args.config}")
        logger.info(f"Datasets: {', '.join(datasets)}")
        logger.info(f"Node ratios: {node_ratios}")
        logger.info(f"Modify ratios: {modify_ratios}")
        logger.info("\nScene-Problem combinations to use:")
        for i, (scene, problem) in enumerate(scene_problem_combinations):
            logger.info(f"{i+1}. {scene}/{problem}")
        
        logger.info(f"\nPlanned to generate {total_tasks} tasks")
        
        # Create temporary directory for config files
        temp_dir = tempfile.mkdtemp()
        
        try:
            # Iterate through all datasets and parameter combinations
            for dataset in datasets:
                for node_ratio in node_ratios:
                    for modify_ratio in modify_ratios:
                        # In this pattern: node_ratio = edge_delete_ratio, modify_ratio = edge_add_ratio
                        edge_delete_ratio = node_ratio
                        edge_add_ratio = modify_ratio
                        
                        start_time = time.time()
                        
                        # Create temporary config file for this combination
                        temp_config = {
                            'scenes_and_problems': scene_problem_combinations,
                            'parameters': {
                                'node_ratio': node_ratio,
                                'modify_ratio': modify_ratio,
                                'edge_delete_ratio': edge_delete_ratio,
                                'edge_add_ratio': edge_add_ratio
                            }
                        }
                        
                        temp_config_file = os.path.join(temp_dir, f"temp_config_{dataset}_{hash(str(temp_config['parameters']))}.json")
                        with open(temp_config_file, 'w') as f:
                            json.dump(temp_config, f)
                        
                        # Build command - using the full path to the script
                        command = [
                            sys.executable, os.path.join(script_dir, "generate_undesirable_datasets.py"),
                            f"--data_name={dataset}",
                            f"--data_root={args.data_root}",
                            f"--node_ratio={node_ratio}",
                            f"--modify_ratio={modify_ratio}",
                            f"--edge_delete_ratio={edge_delete_ratio}",
                            f"--edge_add_ratio={edge_add_ratio}",
                            f"--seed={args.seed}",
                            f"--temp_config={temp_config_file}"
                        ]
                        
                        # Record current task information
                        logger.info("\n" + "="*80)
                        logger.info(f"Executing task {completed_tasks+1}/{total_tasks}:")
                        logger.info(f"Dataset: {dataset}")
                        logger.info(f"Node ratio: {node_ratio}, Modify ratio: {modify_ratio}, " + 
                                 f"Edge delete ratio: {edge_delete_ratio}, Edge add ratio: {edge_add_ratio}")
                        logger.info(f"Command: {' '.join(command)}")
                        
                        try:
                            # Execute command and capture output
                            process = subprocess.Popen(
                                command, 
                                stdout=subprocess.PIPE, 
                                stderr=subprocess.PIPE,
                                text=True,
                                preexec_fn=os.setsid  # Make child processes run in a new session
                            )
                            stdout, stderr = process.communicate()
                            
                            # Log output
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
                        finally:
                            # Clean up temporary config file
                            try:
                                os.remove(temp_config_file)
                            except:
                                pass
                        
                        completed_tasks += 1
                        logger.info(f"Overall progress: {completed_tasks}/{total_tasks} ({completed_tasks/total_tasks*100:.2f}%)")
                        
                        # Avoid high system load, short rest after each task
                        time.sleep(1)
        
            # Clean up temporary config directory
            try:
                os.rmdir(temp_dir)
            except:
                pass
            
            # Record completion information
            end_time = datetime.datetime.now()
            logger.info("\n" + "="*80)
            logger.info(f"Custom batch generation end time: {end_time}")
            logger.info(f"Total duration: {end_time - now_time}")
        
        except Exception as e:
            logger.error(f"Error during task execution: {str(e)}")
    
    except KeyboardInterrupt:
        # Handle keyboard interrupt manually if signal handler misses it
        signal_handler(signal.SIGINT, None)

if __name__ == "__main__":
    main() 