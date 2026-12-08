import os
import numpy as np
import tiktoken

def estimate_tokens(text):
    """
    Estimate the number of tokens in a text using tiktoken.
    Tiktoken provides a more accurate estimation than simple word splitting.
    
    Args:
        text: The input text string
        
    Returns:
        Estimated number of tokens
    """
    try:
        # Use cl100k_base encoder which is used by many recent models
        encoding = tiktoken.get_encoding("cl100k_base")
        tokens = encoding.encode(text)
        return len(tokens)
    except Exception as e:
        # Fallback to simple word splitting if tiktoken fails
        print(f"Error using tiktoken: {e}. Falling back to simple word count.")
        return len(text.split())

def split_text_file(dataset_name):
    """
    Split the original text of the dataset into files with approximately 50000 tokens each
    Using tiktoken for accurate token counting allows us to confidently target this amount
    
    Args:
        dataset_name: The name of the dataset
    """
    # Get the input file path
    input_path = f"datasets/{dataset_name}/raw/x_text.npy"
    
    # Check if the file exists
    if not os.path.exists(input_path):
        print(f"File {input_path} does not exist, skipping processing")
        return
    
    # Read the numpy array file
    text_data = np.load(input_path, allow_pickle=True)
    
    # Create the output directory
    output_dir = f"datasets/{dataset_name}/raw/split_text"
    os.makedirs(output_dir, exist_ok=True)
    
    # Target token count per file - using accurate tiktoken estimation
    target_tokens = 50000
    
    batches = []
    current_batch = []
    current_tokens = 0
    
    # Split based on token count
    for i, text in enumerate(text_data):
        text_tokens = estimate_tokens(text)
        
        # If adding this text would exceed target token count and we already have some texts,
        # save the current batch and start a new one
        if current_tokens + text_tokens > target_tokens and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0
        
        # Add the text to the current batch
        current_batch.append((i, text))
        current_tokens += text_tokens
    
    # Don't forget the last batch
    if current_batch:
        batches.append(current_batch)
    
    # Save the split files
    for i, batch in enumerate(batches):
        output_path = os.path.join(output_dir, f"text_{i}.txt")
        with open(output_path, 'w', encoding='utf-8') as f:
            # Write each text entry directly without identifiers or extra newlines
            for _, text in batch:
                f.write(f"{text}\n")
    
    print(f"The text of the {dataset_name} dataset has been split into {len(batches)} files")
    print(f"Average tokens per file: {sum(estimate_tokens(text) for _, text in [item for batch in batches for item in batch]) / len(batches):.2f}")

def main():
    # Try to import tiktoken, if not available, warn user
    try:
        import tiktoken
    except ImportError:
        print("WARNING: tiktoken library not found. Please install it for more accurate token counting:")
        print("pip install tiktoken")
        print("Proceeding with simple word splitting for token estimation, which may be less accurate.")
    
    # All dataset names
    datasets = [
        'cora', 'citeseer', 'pubmed', 'instagram', 'reddit', 'wikics', 
        'arxiv2023', 'history', 'photo', 'children', 'amazonratings'
    ]
    
    # Process each dataset
    for dataset in datasets:
        print(f"Processing the {dataset} dataset...")
        split_text_file(dataset)
        print(f"{dataset} dataset processing completed")

if __name__ == "__main__":
    main() 