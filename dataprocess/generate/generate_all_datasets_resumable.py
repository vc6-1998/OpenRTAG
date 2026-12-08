import os
import sys
import argparse
import datetime
import warnings
import subprocess
import time
import json
import signal
from itertools import product
from utils.path import DEFAULT_DATA_ROOT, DEFAULT_LOG_ROOT

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.insert(0, root_dir)

# Global variable to track current task index for signal handler
current_task_index = 0
total_tasks = 0

def parse_args():
    parser = argparse.ArgumentParser(description='Batch generate all datasets with all parameter combinations with resume capability')
    parser.add_argument('--resume', action='store_true', help='Continue execution from where it was interrupted')
    parser.add_argument('--log_file', type=str, help='Specify log file to continue from')
    parser.add_argument('--start_idx', type=int, default=0, help='Start execution from specified index')
    parser.add_argument('--data_root', type=str, default=str(DEFAULT_DATA_ROOT), help='Dataset root directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    return parser.parse_args()

def get_task_list():
    # Define all datasets
    datasets = [
        'cora', 'citeseer', 'pubmed', 'instagram', 'reddit', 
        'wikics', 'arxiv2023', 'history', 'photo', 'children', 'amazonratings'
    ]
    
    # Define all hyperparameter values
    param_values = [0.2, 0.4, 0.8, 1.0]
    
    # Generate all task combinations
    tasks = []
    for dataset in datasets:
        for node_ratio, modify_ratio, edge_delete_ratio, edge_add_ratio in product(param_values, repeat=4):
            task = {
                'dataset': dataset,
                'node_ratio': node_ratio,
                'modify_ratio': modify_ratio,
                'edge_delete_ratio': edge_delete_ratio,
                'edge_add_ratio': edge_add_ratio
            }
            tasks.append(task)
    
    return tasks

def find_last_completed_task(log_file):
    if not os.path.exists(log_file):
        return -1
    
    with open(log_file, 'r') as f:
        lines = f.readlines()
    
    for i in range(len(lines) - 1, -1, -1):
        if 'Overall progress:' in lines[i]:
            parts = lines[i].split('/')
            if len(parts) >= 2:
                try:
                    completed = int(parts[0].split(':')[-1].strip())
                    return completed - 1  # Return index of the last completed task
                except:
                    pass
    return -1

def main():
    global current_task_index, total_tasks
    warnings.filterwarnings("ignore")
    args = parse_args()
    
    # Define signal handler for graceful termination
    def signal_handler(sig, frame):
        print(f"\n\nBatch processing task interrupted by user! Recording current progress (task {current_task_index}/{total_tasks})...")
        
        # Update status file with interruption information
        status_file = os.path.join(str(DEFAULT_LOG_ROOT), "batch_generation", "task_status.json")
        if os.path.exists(status_file):
            try:
                with open(status_file, 'r') as f:
                    task_status = json.load(f)
                
                # Add interruption marker with timestamp and position
                task_status["_interrupted"] = {
                    "time": str(datetime.datetime.now()),
                    "task_index": current_task_index,
                    "total_tasks": total_tasks
                }
                
                with open(status_file, 'w') as f:
                    json.dump(task_status, f, indent=2)
                
                print(f"Progress saved. Use --resume option to continue from task {current_task_index} next time")
            except Exception as e:
                print(f"Error saving progress: {e}")
        
        # Create an interruption log file
        log_dir = os.path.join(str(DEFAULT_LOG_ROOT), "batch_generation")
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
            
        interrupt_log = os.path.join(log_dir, f"batch_generation_interrupted_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
        try:
            with open(interrupt_log, 'w') as f:
                f.write(f"Batch processing task interrupted at {datetime.datetime.now()}\n")
                f.write(f"Current task: {current_task_index}/{total_tasks}\n")
        except Exception as e:
            print(f"Error writing interruption log: {e}")
            
        # Terminate all child processes
        try:
            os.killpg(os.getpgid(0), signal.SIGTERM)
        except Exception as e:
            print(f"Error terminating child processes: {e}")
            
        sys.exit(0)
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Get all tasks
    all_tasks = get_task_list()
    total_tasks = len(all_tasks)
    
    # Determine starting index
    start_index = args.start_idx
    if args.resume:
        if args.log_file:
            last_completed = find_last_completed_task(args.log_file)
            if last_completed >= 0:
                start_index = last_completed + 1
                print(f"Continuing execution from task {start_index} (total {total_tasks} tasks)")
            else:
                print(f"Unable to determine last execution position from log file, starting from the beginning")
        else:
            # Find the most recent log file
            log_dir = os.path.join(str(DEFAULT_LOG_ROOT), "batch_generation")
            if os.path.exists(log_dir):
                log_files = [f for f in os.listdir(log_dir) if f.startswith("batch_generation_")]
                if log_files:
                    latest_log = max(log_files, key=lambda x: os.path.getmtime(os.path.join(log_dir, x)))
                    last_completed = find_last_completed_task(os.path.join(log_dir, latest_log))
                    if last_completed >= 0:
                        start_index = last_completed + 1
                        print(f"Continuing execution from task {start_index} (total {total_tasks} tasks)")
    
    # Create status file
    status_file = os.path.join(str(DEFAULT_LOG_ROOT), "batch_generation", "task_status.json")
    task_status = {}
    if os.path.exists(status_file):
        with open(status_file, 'r') as f:
            task_status = json.load(f)
    
    # Create main log file
    now_time = datetime.datetime.now()
    main_log_dir = os.path.join(str(DEFAULT_LOG_ROOT), "batch_generation")
    if not os.path.exists(main_log_dir):
        os.makedirs(main_log_dir)
    
    log_filename = f"batch_generation_{str(now_time).replace(':', '-')}.log"
    if args.resume and args.log_file:
        log_filename = os.path.basename(args.log_file)
    
    main_log_file = os.path.join(main_log_dir, log_filename)
    log_mode = 'a' if args.resume and os.path.exists(main_log_file) else 'w'
    
    try:
        with open(main_log_file, log_mode) as log:
            if log_mode == 'w':
                log.write(f"Batch generation start time: {now_time}\n")
                log.write(f"Planned to generate {total_tasks} dataset combinations\n")
            else:
                log.write(f"\n=== Resumed execution time: {now_time} ===\n")
                log.write(f"Continuing execution from task {start_index}/{total_tasks}\n")
            
            # Execute remaining tasks
            for i in range(start_index, total_tasks):
                # Update current task index for signal handler
                current_task_index = i
                
                task = all_tasks[i]
                task_key = f"{task['dataset']}_{task['node_ratio']}_{task['modify_ratio']}_{task['edge_delete_ratio']}_{task['edge_add_ratio']}"
                
                # Check if task was already completed
                if task_key in task_status and task_status[task_key] == 'completed':
                    log.write(f"\nTask {i+1}/{total_tasks} was already completed, skipping\n")
                    log.flush()
                    continue
                
                start_time = time.time()
                
                # Get script directory path
                script_dir = os.path.dirname(os.path.abspath(__file__))
                
                # Build command - using the full path to the script
                command = [
                    sys.executable, os.path.join(script_dir, "generate_undesirable_datasets.py"),
                    f"--data_name={task['dataset']}",
                    f"--data_root={args.data_root}",
                    f"--node_ratio={task['node_ratio']}",
                    f"--modify_ratio={task['modify_ratio']}",
                    f"--edge_delete_ratio={task['edge_delete_ratio']}",
                    f"--edge_add_ratio={task['edge_add_ratio']}",
                    f"--seed={args.seed}"
                ]
                
                # Record current task information
                log.write("\n" + "="*80 + "\n")
                log.write(f"Executing task {i+1}/{total_tasks}:\n")
                log.write(f"Dataset: {task['dataset']}, Node ratio: {task['node_ratio']}, Modify ratio: {task['modify_ratio']}, " + 
                          f"Edge delete ratio: {task['edge_delete_ratio']}, Edge add ratio: {task['edge_add_ratio']}\n")
                log.write(f"Command: {' '.join(command)}\n")
                log.flush()
                
                task_success = False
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
                        log.write("Task completed successfully\n")
                        task_success = True
                    else:
                        log.write("Task execution failed\n")
                        log.write("Standard output:\n")
                        log.write(stdout + "\n")
                        log.write("Error output:\n")
                        log.write(stderr + "\n")
                    
                    elapsed = time.time() - start_time
                    log.write(f"Task duration: {elapsed:.2f} seconds\n")
                    
                except Exception as e:
                    log.write(f"Execution error: {str(e)}\n")
                
                # Update task status
                task_status[task_key] = 'completed' if task_success else 'failed'
                with open(status_file, 'w') as f:
                    json.dump(task_status, f, indent=2)
                
                log.write(f"Overall progress: {i+1}/{total_tasks} ({(i+1)/total_tasks*100:.2f}%)\n")
                log.flush()
                
                # Avoid high system load, short rest after each task
                time.sleep(1)
            
            # Record completion information
            end_time = datetime.datetime.now()
            log.write("\n" + "="*80 + "\n")
            log.write(f"Batch generation end time: {end_time}\n")
            log.write(f"Total duration: {end_time - now_time}\n")
            
            # Statistics for successful/failed tasks
            success_count = sum(1 for status in task_status.values() if status == 'completed')
            fail_count = sum(1 for status in task_status.values() if status == 'failed')
            log.write(f"Successful tasks: {success_count}, Failed tasks: {fail_count}, Total tasks: {total_tasks}\n")
    
    except KeyboardInterrupt:
        # Handle keyboard interrupt manually if signal handler misses it
        signal_handler(signal.SIGINT, None)

if __name__ == "__main__":
    main() 
