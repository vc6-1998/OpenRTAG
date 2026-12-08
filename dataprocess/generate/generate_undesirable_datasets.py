import os
import sys
import argparse
import datetime
import warnings
import json

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.insert(0, root_dir)

import torch
import numpy as np
from dataprocess.undir import UnDirDataset
from dataprocess.undesirable_data import UndesirableDataGenerator
from logger import Logger
from utils.utils import seed_everything
from utils.path import DEFAULT_DATA_ROOT, DEFAULT_LOG_ROOT, resolve_data_root

def main():
    warnings.filterwarnings("ignore")
    
    # set the config parameters
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument('--data_name', type=str, required=True, help='Name of the dataset')
    parser.add_argument('--data_root', type=str, default=str(DEFAULT_DATA_ROOT), help='Dataset root directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--node_ratio', type=float, default=0.2, help='Node ratio for data generation')
    parser.add_argument('--modify_ratio', type=float, default=0.2, help='Modification ratio for data generation')
    parser.add_argument('--edge_delete_ratio', type=float, default=0.2, help='Edge deletion ratio for data generation')
    parser.add_argument('--edge_add_ratio', type=float, default=0.2, help='Edge addition ratio for data generation')
    parser.add_argument('--temp_config', type=str, help='Temporary configuration file path')
    args = parser.parse_args()
    args.data_root = str(resolve_data_root(args.data_root))
    
    dataset_name = args.data_name
    
    # initialize the log
    now_time = datetime.datetime.now()
    log_dir = os.path.join(str(DEFAULT_LOG_ROOT), "augmentation", dataset_name)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    logger_name = os.path.join(log_dir, str(now_time).replace(':', '-') + ".log")
    logger = Logger(logger_name)
    
    logger.info(f"Data augmentation process started: {now_time}")
    logger.info(f"Dataset: {dataset_name}")
    
    # set the random seed
    seed_everything(args.seed)
    logger.info(f"Random seed set to: {args.seed}")
    
    # load the dataset
    try:
        if args.data_name in ['cora', 'citeseer', 'pubmed', 'instagram', 'reddit', 'wikics', 
                              'arxiv2023', 'history', 'photo', 'children', 'amazonratings']:
            dataset = UnDirDataset(args.data_name, args.data_root, 100)
            logger.info(f"Successfully loaded dataset: {args.data_name}")
            logger.info(f"Number of nodes: {dataset.num_node}, Number of edges: {dataset.num_edge}")
            logger.info(f"Number of features: {dataset.num_features}, Number of classes: {dataset.num_classes}")
        else:
            logger.error(f"Unrecognized dataset: {args.data_name}")
            return
    except Exception as e:
        logger.error(f"Failed to load dataset: {str(e)}")
        return
    
    # create the data augmentor
    augmenter = UndesirableDataGenerator(dataset, args, logger)
    
    # Load temporary config if provided
    if args.temp_config and os.path.exists(args.temp_config):
        try:
            with open(args.temp_config, 'r') as f:
                temp_config = json.load(f)
            
            # Get scenes and problems to generate
            scenes_and_problems = temp_config.get('scenes_and_problems', [])
            
            # Generate data for each specified scene and problem
            logger.info("Starting data generation for specified scenes and problems...")
            for scene, problem in scenes_and_problems:
                logger.info(f"Generating {scene}/{problem}...")
                
                if scene == 'sparsity':
                    if problem == 'structure':
                        augmenter.sparsity_gen.generate_structure_sparsity()
                    elif problem == 'label':
                        augmenter.sparsity_gen.generate_label_sparsity()
                    elif problem == 'text':
                        augmenter.sparsity_gen.generate_text_sparsity(save=True)
                    elif problem == 'text_label':
                        augmenter.sparsity_gen.generate_text_label_sparsity()
                
                elif scene == 'noise':
                    if problem == 'structure':
                        augmenter.noise_gen.generate_structure_noise()
                    elif problem == 'label':
                        augmenter.noise_gen.generate_label_noise()
                    elif problem == 'text':
                        augmenter.noise_gen.generate_text_noise(save=True)
                    elif problem == 'text_label':
                        augmenter.noise_gen.generate_text_label_noise()
                
                elif scene == 'imbalance':
                    if problem == 'structure':
                        augmenter.imbalance_gen.generate_structure_imbalance()
                    elif problem == 'label':
                        augmenter.imbalance_gen.generate_label_imbalance()
                    elif problem == 'text':
                        augmenter.imbalance_gen.generate_text_imbalance()
            
            logger.info("Data augmentation process completed!")
            
        except Exception as e:
            logger.error(f"Error processing temporary config: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return
    else:
        # If no temp config provided, generate all data as before
        try:
            logger.info("Data augmentation process started...")
            logger.info(f"Parameter settings: Node ratio={args.node_ratio}, Modify ratio={args.modify_ratio}, Edge delete ratio={args.edge_delete_ratio}, Edge add ratio={args.edge_add_ratio}")
            
            augmenter.generate_all()
            
            logger.info("Data augmentation process completed!")
        except Exception as e:
            logger.error(f"Data augmentation process error: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
    
if __name__ == "__main__":
    main() 
