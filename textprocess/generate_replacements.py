"""
Usage:
python textprocess/generate_replacements.py [--config CONFIG_FILE] [--datasets DATASET1 DATASET2 ...]

Examples:
1. Using a configuration file:
   python textprocess/generate_replacements.py --config textprocess/replacements_config.yaml

2. Specifying datasets directly:
   python textprocess/generate_replacements.py --datasets cora pubmed wikics

Note: When both --config and --datasets are provided, the --datasets argument takes precedence.
"""

import os
import sys
import re
import signal
import argparse
import time
import datetime
import ast
import yaml
from openai import OpenAI
import schedule

# Add the project root to the path to import the Logger
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from logger import Logger
from utils.credentials import require_api_key

# Initialize logger
log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "log", "replacements_generation")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"generate_replacements_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logger = Logger(log_file)

# Global variables
should_stop = False

# API settings (will be populated from config or defaults)
api_settings = {}

# Runtime settings (will be populated from config or defaults)
runtime_settings = {
    'enable_time_restriction': True,  # Default to enabled for backwards compatibility
    'start_cutoff_time': "08:30",
    'end_cutoff_time': "12:00"
}

def get_dataset_classes(dataset):
    """
    Get the class names for a specific dataset
    
    Args:
        dataset: Name of the dataset
        
    Returns:
        str: Formatted string of class names for the dataset
    """
    dataset_classes = {
        "cora": ['Case Based', 'Genetic Algorithms', 'Neural Networks', 'Probabilistic Methods', 'Reinforcement Learning', 'Rule Learning', 'Theory'],
        "citeseer": ['Agents', 'Machine Learning', 'Information Retrieval', 'Database', 'Human-computer Interaction', 'Artificial Intelligence'],
        "pubmed": ['Diabetes Mellitus Experimental', 'Diabetes Mellitus Type 1', 'Diabetes Mellitus Type 2'],
        "history": ['World', 'Americas', 'Asia', 'Military', 'Europe', 'Russia', 'Africa', 'Ancient Civilizations', 'Middle East', 'Historical Study & Educational Resources', 'Australia & Oceania', 'Arctic & Antarctica'],
        "photo": ['Film Photography', 'Video', 'Digital Cameras', 'Accessories', 'Binoculars & Scopes', 'Lenses', 'Bags & Cases', 'Lighting & Studio', 'Flashes', 'Tripods & Monopods', 'Underwater Photography', 'Video Surveillance'],
        "children": ['Literature & Fiction', 'Animals', 'Growing Up & Facts of Life', 'Fairy Tales Folk Tales & Myths', 'Activities Crafts & Games', 'Action & Adventure', 'Geography & Cultures', 'Education & Reference', 'Arts Music & Photography', 'Holidays & Celebrations', 'Science Nature & How It Works', 'Biographies'],
        "amazonratings": ['5 score', '4.5 score', '4 score', '3.5 score', '0-3 score'],
        "instagram": ['Commercial User', 'Normal User'],
        "reddit": ['Popular User', 'Unpopular User'],
        "wikics": ['Computational Linguistics', 'Databases', 'Operating Systems', 'Computer Architecture', 'Computer Security', 'Internet Protocols', 'Computer File Systems', 'DistributComputing Architecture', 'Web Technology', 'Programming Language Topics'],
        "arxiv2023": ['该数据集缺少类别信息，需要你根据自己的知识进行补充']
    }
    
    # Return the classes for the dataset if available, otherwise return empty string
    if dataset in dataset_classes:
        return str(dataset_classes[dataset])
    else:
        logger.warning(f"No class information available for dataset {dataset}")
        return "[]"

def signal_handler(sig, frame):
    """
    Handle signals (CTRL+C) to properly terminate the program
    """
    global should_stop
    logger.info(f"Received signal {sig}, stopping...")
    should_stop = True

def setup_signal_handlers():
    """
    Setup signal handlers to handle program termination
    """
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

def check_time():
    """
    Check if current time is between the configured cutoff times, if so trigger termination
    This ensures the program stops during the specified time window if time restriction is enabled
    """
    global should_stop
    
    # If time restriction is disabled, don't check time
    if not runtime_settings.get('enable_time_restriction', True):
        return
    
    current_time = datetime.datetime.now().time()
    
    # Parse cutoff times from settings
    start_time_str = runtime_settings.get('start_cutoff_time', '08:30')
    end_time_str = runtime_settings.get('end_cutoff_time', '12:00')
    
    start_hour, start_minute = map(int, start_time_str.split(':'))
    end_hour, end_minute = map(int, end_time_str.split(':'))
    
    # Define cut-off time range
    start_cutoff = datetime.time(start_hour, start_minute)
    end_cutoff = datetime.time(end_hour, end_minute)
    
    # Check if current time is within the cutoff range
    if start_cutoff <= current_time <= end_cutoff:
        logger.info(f"Current time ({current_time.strftime('%H:%M:%S')}) is between {start_time_str} and {end_time_str}, stopping the program...")
        should_stop = True

def schedule_termination_check():
    """
    Schedule regular checks for termination time
    More frequent checks (every 30 seconds) for better responsiveness
    """
    schedule.every(30).seconds.do(check_time)

def read_split_text(file_path):
    """
    Read the content of a split text file
    
    Args:
        file_path: Path to the split text file
        
    Returns:
        str: Content of the file
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error reading file {file_path}: {e}")
        return ""

def extract_replacements(api_response):
    """
    Extract the replacements dictionary from the API response
    Handle various response formats including those with code blocks
    
    Args:
        api_response: The response from the API
        
    Returns:
        dict: The extracted replacements dictionary or empty dict if extraction fails
    """
    try:
        logger.info(f"Attempting to extract dictionary from response: {api_response[:100]}...")
        
        # Clean the response by removing potential code block markers
        cleaned_response = api_response
        
        # Remove markdown code block markers if present
        code_block_patterns = [r'```python\s*', r'```\s*$', r'```']
        for pattern in code_block_patterns:
            cleaned_response = re.sub(pattern, '', cleaned_response, flags=re.MULTILINE)
        
        # Try to find a Python dictionary definition
        dict_patterns = [
            # Pattern for standard "domain_specific_replacements = {" format
            r'domain_specific_replacements\s*=\s*({.*?})',
            # Backup pattern for just a dictionary
            r'({[\s\S]*?"[\w\s]+"\s*:\s*"[\w\s]+".+?})'
        ]
        
        for pattern in dict_patterns:
            match = re.search(pattern, cleaned_response, re.DOTALL)
            if match:
                dict_str = match.group(1)
                # Clean up the dictionary string if needed
                dict_str = dict_str.strip()
                
                # Handle trailing commas that might cause ast.literal_eval to fail
                dict_str = re.sub(r',\s*}', '}', dict_str)
                
                try:
                    # Try to parse the dictionary
                    replacements_dict = ast.literal_eval(dict_str)
                    logger.info(f"Successfully extracted dictionary with {len(replacements_dict)} items")
                    
                    # Verify that the dictionary is not empty
                    if not replacements_dict:
                        logger.warning("Extracted dictionary is empty")
                        return {}
                        
                    return replacements_dict
                except (SyntaxError, ValueError) as e:
                    logger.error(f"Failed to parse dictionary: {e}")
                    # Continue to next pattern
        
        # If we got here, pattern matching failed, try a different approach
        # Look for key-value pairs directly
        logger.warning("Standard pattern matching failed, attempting to extract key-value pairs directly")
        pair_pattern = r'"(.*?)"\s*:\s*"(.*?)"'
        pairs = re.findall(pair_pattern, cleaned_response)
        
        if pairs:
            replacements_dict = {key: value for key, value in pairs}
            logger.info(f"Extracted {len(replacements_dict)} key-value pairs directly")
            
            # Verify that the dictionary is not empty
            if not replacements_dict:
                logger.warning("Extracted dictionary is empty")
                return {}
                
            return replacements_dict
            
        logger.error("Could not extract replacements with any method")
        return {}
    
    except Exception as e:
        logger.error(f"Error extracting replacements: {e}")
        return {}

def update_replacements_file(dataset, replacements):
    """
    Update or create the specific_replacements.py file for a dataset
    
    Args:
        dataset: Name of the dataset
        replacements: Dictionary of replacements to add
    """
    file_path = f"datasets/{dataset}/raw/specific_replacements.py"
    
    existing_replacements = {}
    
    # Check if file exists and read existing replacements
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Extract existing replacements
            pattern = r'domain_specific_replacements\s*=\s*{.*?}'
            match = re.search(pattern, content, re.DOTALL)
            
            if match:
                dict_str = match.group(0)
                dict_part = re.search(r'{.*?}', dict_str, re.DOTALL)
                if dict_part:
                    existing_replacements = ast.literal_eval(dict_part.group(0))
        except Exception as e:
            logger.error(f"Error reading existing replacements for {dataset}: {e}")
    
    # Merge existing and new replacements, ensuring no duplicates
    for key, value in replacements.items():
        if key not in existing_replacements:
            existing_replacements[key] = value
    
    # Write the updated replacements
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write("domain_specific_replacements = {\n")
            for key, value in existing_replacements.items():
                f.write(f'    "{key}": "{value}",\n')
            f.write("}\n")
        
        logger.info(f"Updated replacements file for {dataset} with {len(replacements)} new entries")
    except Exception as e:
        logger.error(f"Error writing replacements file for {dataset}: {e}")

def call_api(dataset, text_content, max_retries=3):
    """
    Call the API to generate replacements
    
    Args:
        dataset: Name of the dataset
        text_content: Text content to send to the API
        max_retries: Maximum number of retries if extraction fails
        
    Returns:
        dict: Generated replacements
    """
    # Check time before API call to avoid costly calls after cutoff
    check_time()
    if should_stop:
        logger.info("Time limit reached before API call, skipping...")
        return {}
    
    # Get dataset classes
    dataset_classes = get_dataset_classes(dataset)
    
    # Create the prompt
    prompt = f"""# 背景

我需要对一种文本属性图 (TAG) 数据集`{dataset}`进行**数据增强**，具体而言，我需要你为我制作一份**词典**，以便于我对数据集中的文本属性进行单词替换，将带有较大信息量的、易于分类的专业词汇替换成为模糊的、信息量小的范化词，使得文本**更不容易被模型分类**，例如将`machine learning`替换成`some techniques`。以下是具体细节：

# 具体细节

## 数据集的所有类别

{dataset_classes}

## 输入

数据集中的文本属性，`arxiv2023`与`pubmed`数据集每两行对应一个节点的文本内容，其他数据集每一行对应一个节点的文本内容，行之间使用`\\n`分隔。文本附在提示词最后一部分。

## 处理方法

遍历各节点的文本，判断文本当中哪些单词对于节点分类可能有利，并构思相应的范化词来替代这些单词。随后将这些单词与范化词的映射添加进词典当中

## 输出格式要求

请**严格**按照以下格式输出：

```python
domain_specific_replacements = {{
    "关键词1": "替代词1",
    "关键词2": "替代词2",
    "关键词3": "替代词3",
    ...
}}
```

请**注意**：
1. 不要输出任何额外的文字解释、分析或评论
2. 确保字典格式正确，每个键值对用逗号分隔
3. 确保字符串使用双引号而非单引号
4. 关键词与替代词之间使用`: `分隔，不要使用其他字符
5. 最后一项之后不要有尾随逗号
6. 关键词与替代词应为同一语言，禁止将英文关键词替换为中文替代词
7. 关键词不应为广泛使用的单词，但是允许关键词中包含它们。这些单词包括但不限于：

```python
GRAMMAR_WORDS = {{
    # Articles
    "a", "an", "the",
    
    # Prepositions
    "of", "to", "in", "on", "at", "by", "for", "with", "about", "against", "between", 
    "into", "through", "during", "before", "after", "above", "below", "from", "up", 
    "down", "over", "under", "around", "among", "across", "along", "beyond", "within",
    
    # Conjunctions
    "and", "but", "or", "so", "because", "if", "when", "where", "while", "although", 
    "though", "unless", "since", "as", "whether", "while", "whereas", "provided",
    
    # Question words
    "what", "when", "where", "who", "whom", "whose", "which", "why", "how",
    
    # Pronouns
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "her", "its", "our", "their", "mine", "yours", "hers", "ours", "theirs",
    "this", "that", "these", "those", "such", "same",
    
    # Auxiliary verbs
    "be", "am", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did", "doing",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    
    # Common adjectives
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "than", "too", "very",
    
    # Common adverbs
    "also", "just", "now", "then", "there", "here", "very", "well", "too", "so",
    "quite", "rather", "really", "simply", "surely", "certainly", "probably",
    
    # Numbers and quantifiers
    "one", "two", "three", "many", "much", "more", "most", "several", "some",
    
    # Time-related words
    "today", "tomorrow", "yesterday", "now", "then", "soon", "later", "early",
    
    # Common verbs
    "get", "got", "gotten", "make", "made", "take", "took", "taken", "give", "gave", "given",
    "go", "went", "gone", "come", "came", "come", "see", "saw", "seen", "know", "knew", "known",
    "think", "thought", "feel", "felt", "find", "found", "say", "said", "tell", "told",
    
    # Common nouns
    "thing", "things", "stuff", "way", "time", "day", "year", "people", "person",
    "place", "work", "life", "world", "part", "kind", "sort", "type", "group",
    
    # Common expressions
    "kind of", "sort of", "type of", "in fact", "for example", "for instance",
    "as well", "as well as", "in addition", "in addition to", "in order to",
    "in terms of", "in case of", "in spite of", "in view of", "in accordance with",
    
    # Common abbreviations
    "etc", "e.g", "i.e", "vs", "etc.", "e.g.", "i.e.", "vs.",
    
    # Common contractions
    "don't", "doesn't", "didn't", "can't", "won't", "wouldn't", "shouldn't",
    "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
    "it's", "that's", "what's", "who's", "where's", "when's", "why's", "how's",
    "let's", "there's", "here's", "you're", "they're", "we're", "he's", "she's"
}}
```

# 原始文本属性

---

{text_content}
"""

    # Enhanced prompt for retries
    retry_prompt = f"""# 错误提示
    
你之前的回答格式有误，无法被正确解析。请严格按照下面的格式输出一个Python字典：

```python
domain_specific_replacements = {{
    "关键词1": "替代词1",
    "关键词2": "替代词2",
    "关键词3": "替代词3"
}}
```

不要加入任何其他文字、注释或说明，只输出这个字典。确保：
1. 使用双引号而不是单引号
2. 每个键值对用逗号分隔
3. 最后一项后不要有尾随逗号
4. 字典格式必须是有效的Python语法

请从以下文本中提取关键词并创建替换映射：

---

{text_content}
"""
    
    current_prompt = prompt
    attempts = 0
    
    while attempts < max_retries:
        attempts += 1
        try:
            # Initialize the OpenAI client
            client = OpenAI(
                api_key=require_api_key(
                    "OPENRTAG_REPLACEMENTS_API_KEY", "DEEPSEEK_API_KEY",
                    configured_key=api_settings.get("key"),
                ),
                base_url=api_settings.get("base_url"),
            )
            
            # Call the API
            logger.info(f"Calling API for dataset {dataset} (attempt {attempts}/{max_retries}, using model parameter: {api_settings.get('model')})...")
            start_time = time.time()
            
            response = client.chat.completions.create(
                model=api_settings.get('model'),
                messages=[
                    {"role": "user", "content": current_prompt}
                ],
                stream=False
            )
            
            elapsed_time = time.time() - start_time
            logger.info(f"API call completed in {elapsed_time:.2f} seconds")
            
            # Check time after API call to prevent further processing if needed
            check_time()
            if should_stop:
                logger.info("Time limit reached after API call, saving results and stopping...")
                # Still extract and return the replacements we got from this call
            
            # Extract and return replacements
            api_response = response.choices[0].message.content
            logger.info(f"API response: {api_response[:600]}...")  # Log first 600 chars
            
            replacements = extract_replacements(api_response)
            
            # If we successfully extracted replacements, return them
            if replacements:
                logger.info(f"Successfully extracted {len(replacements)} replacements on attempt {attempts}")
                return replacements
            
            # If extraction failed and we have retries left, use the retry prompt
            logger.warning(f"Failed to extract replacements on attempt {attempts}, retrying...")
            current_prompt = retry_prompt
            
        except Exception as e:
            logger.error(f"Error calling API (attempt {attempts}): {e}")
            if attempts < max_retries:
                logger.info(f"Retrying in 5 seconds...")
                time.sleep(5)  # Add a small delay before retrying
            
    # If we've exhausted all retries
    logger.error(f"Failed to extract replacements after {max_retries} attempts")
    return {}

def parse_dataset_entry(entry):
    """
    Parse a dataset entry from the config file
    
    Supports two formats:
    1. Simple string: 'dataset_name' - Process all files
    2. Range format: 'dataset_name[start,end]' - Process files from start to end (inclusive)
    
    Args:
        entry: Dataset entry string from config
        
    Returns:
        tuple: (dataset_name, file_range) where file_range is None or (start, end)
    """
    # Check if this entry has a range specification
    match = re.match(r"'?([^'\[\]]+)'?\[(\d+),\s*(\d+)\]", entry)
    if match:
        dataset = match.group(1)
        start = int(match.group(2))
        end = int(match.group(3))
        return dataset, (start, end)
    
    # No range, just return the dataset name with any quotes removed
    dataset = entry.strip("'\"")
    return dataset, None

def process_dataset(dataset_entry, max_retries=3):
    """
    Process a single dataset with optional file range
    
    Args:
        dataset_entry: Dataset entry that may include a file range
        max_retries: Maximum number of retries if API extraction fails
    """
    # Parse the dataset entry to extract dataset name and optional file range
    dataset, file_range = parse_dataset_entry(dataset_entry)
    
    logger.info(f"Processing dataset: {dataset}" + 
               (f" (files {file_range[0]} to {file_range[1]})" if file_range else ""))
    
    # Check if the dataset directory exists
    dataset_dir = f"datasets/{dataset}/raw/split_text"
    if not os.path.exists(dataset_dir):
        logger.error(f"Dataset directory {dataset_dir} does not exist")
        return
    
    # Get all text files
    text_files = [f for f in os.listdir(dataset_dir) if f.startswith("text_") and f.endswith(".txt")]
    text_files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))  # Sort by number
    
    # Filter files by range if specified
    if file_range:
        start_idx, end_idx = file_range
        filtered_files = []
        for file in text_files:
            try:
                file_idx = int(file.split("_")[1].split(".")[0])
                if start_idx <= file_idx <= end_idx:
                    filtered_files.append(file)
            except (IndexError, ValueError):
                # Skip files that don't match the expected pattern
                pass
        text_files = filtered_files
    
    logger.info(f"Found {len(text_files)} text files for {dataset}")
    
    # Process each text file
    for text_file in text_files:
        if should_stop:
            logger.info(f"Stopping processing of {dataset}")
            return
        
        file_path = os.path.join(dataset_dir, text_file)
        logger.info(f"Processing file: {file_path}")
        
        # Read the text file
        text_content = read_split_text(file_path)
        if not text_content:
            logger.warning(f"File {file_path} is empty or could not be read, skipping")
            continue
        
        # Call the API to get replacements, with retry mechanism
        replacements = call_api(dataset, text_content, max_retries=max_retries)
        
        # Update the replacements file
        if replacements:
            update_replacements_file(dataset, replacements)
        
        # Run the scheduled tasks
        schedule.run_pending()

def load_config(config_file):
    """
    Load configuration from YAML file
    
    Args:
        config_file: Path to the YAML configuration file
        
    Returns:
        list: List of dataset entries (which may include range specifications)
    """
    global api_settings, runtime_settings
    
    # Set default API configuration
    default_api_settings = {
        'key': "",
        'base_url': "https://api.deepseek.com",
        'model': "deepseek-reasoner"
    }
    
    # Initialize API settings with default values
    api_settings = default_api_settings.copy()
    
    # If configuration file is provided, load settings from it
    if config_file:
        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            
            logger.info(f"Loaded configuration from {config_file}")
            
            # Update API settings if provided
            if 'api' in config:
                api_settings.update(config['api'])
            
            # Update runtime settings if provided
            if 'runtime' in config:
                runtime_settings.update(config['runtime'])
                logger.info(f"Time restriction: {'Enabled' if runtime_settings.get('enable_time_restriction') else 'Disabled'}")
                if runtime_settings.get('enable_time_restriction'):
                    logger.info(f"Time restriction window: {runtime_settings.get('start_cutoff_time')} - {runtime_settings.get('end_cutoff_time')}")
            
            logger.info(f"Using API model: {api_settings.get('model')}")
            
            # Return the datasets list if available, including any range specifications
            if 'datasets' in config and config['datasets']:
                return config['datasets']
            else:
                logger.warning("No datasets specified in config file")
                return []
        
        except Exception as e:
            logger.error(f"Error loading config file {config_file}: {e}")
            # Continue with default values
            return []
    else:
        logger.info("No configuration file provided, using default API settings")
        logger.info(f"Time restriction: {'Enabled' if runtime_settings.get('enable_time_restriction') else 'Disabled'}")
        return []

def main():
    """
    Main function
    """
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Generate replacements for TAG datasets")
    parser.add_argument("--datasets", nargs="+", help="List of datasets to process")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum number of retries if API extraction fails")
    args = parser.parse_args()
    
    datasets = []
    
    # Load datasets from config file if provided
    if args.config:
        datasets = load_config(args.config)
    
    # Command line datasets take precedence
    if args.datasets:
        datasets = args.datasets
    
    # Check if we have datasets to process
    if not datasets:
        logger.error("No datasets specified. Please provide datasets via --datasets or --config arguments.")
        sys.exit(1)
    
    # Setup signal handlers
    setup_signal_handlers()
    
    # Schedule termination check
    schedule_termination_check()
    
    # Log the datasets we'll be processing (extract just the names for the log message)
    dataset_names = [parse_dataset_entry(d)[0] for d in datasets]
    logger.info(f"Starting replacements generation for datasets: {', '.join(dataset_names)}")
    logger.info(f"Maximum retry attempts: {args.max_retries}")
    
    # Get the start date for reference
    start_date = datetime.datetime.now().date()
    logger.info(f"Start date: {start_date}")
    
    # Process each dataset
    for dataset_entry in datasets:
        # Check if we've crossed to a new day during the cutoff window
        if runtime_settings.get('enable_time_restriction'):
            current_date = datetime.datetime.now().date()
            if current_date > start_date:
                current_time = datetime.datetime.now().time()
                
                # Parse cutoff times
                start_time_str = runtime_settings.get('start_cutoff_time', '08:30')
                end_time_str = runtime_settings.get('end_cutoff_time', '12:00')
                
                start_hour, start_minute = map(int, start_time_str.split(':'))
                end_hour, end_minute = map(int, end_time_str.split(':'))
                
                start_cutoff = datetime.time(start_hour, start_minute)
                end_cutoff = datetime.time(end_hour, end_minute)
                
                if start_cutoff <= current_time <= end_cutoff:
                    logger.info(f"It's between {start_time_str} and {end_time_str} on a new day, stopping...")
                    break
            
        if should_stop:
            logger.info("Stopping due to signal or time limit")
            break
        
        process_dataset(dataset_entry, max_retries=args.max_retries)
    
    logger.info("Replacements generation completed")

if __name__ == "__main__":
    main() 