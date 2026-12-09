"""Check and update selected dictionaries with python -m textprocess.check_replacements."""

import re
import argparse
import unicodedata

from logger import Logger
from dataprocess.replacements import load_replacements, save_replacements
from utils.path import DEFAULT_DATA_ROOT, DEFAULT_LOG_ROOT

# Common grammar words set
GRAMMAR_WORDS = {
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
}

def is_grammar_word(word):
    """
    Check if a word is a grammar word
    
    Args:
        word: Word to check
        
    Returns:
        bool: True if it's a grammar word, False otherwise
    """
    word = word.lower().strip()
    return word in GRAMMAR_WORDS

def contains_chinese(text):
    """
    Check if text contains Chinese characters
    
    Args:
        text: Text to check
        
    Returns:
        bool: True if it contains Chinese characters, False otherwise
    """
    for char in text:
        if 'CJK' in unicodedata.name(char, ''):
            return True
    return False

def is_mixed_language(key, value):
    """
    Check if the key-value pair has mixed languages (Chinese-English)
    
    Args:
        key: The key
        value: The value
        
    Returns:
        bool: True if languages are mixed, False otherwise
    """
    key_has_chinese = contains_chinese(key)
    value_has_chinese = contains_chinese(value)
    
    # If key and value have different Chinese status, consider it mixed language
    return key_has_chinese != value_has_chinese

def read_replacements_file(file_path):
    """
    Read replacements dictionary file
    
    Args:
        file_path: Path to the file
        
    Returns:
        dict: Replacements dictionary, or empty dict if file doesn't exist or reading fails
    """
    if not file_path.is_file():
        logger.warning(f"File {file_path} does not exist")
        return {}
    
    try:
        return load_replacements(file_path)
    except (OSError, SyntaxError, ValueError) as e:
        logger.error(f"Error reading file {file_path}: {e}")
        return {}

def write_replacements_file(file_path, replacements):
    """
    Write replacements dictionary to file
    
    Args:
        file_path: Path to the file
        replacements: Replacements dictionary
    """
    try:
        save_replacements(file_path, replacements)
        
        logger.info(f"Updated file {file_path}")
    except Exception as e:
        logger.error(f"Error writing file {file_path}: {e}")

def check_and_fix_replacements(dataset):
    """
    Check and fix replacements dictionary for a specific dataset
    
    Args:
        dataset: Dataset name
        
    Returns:
        tuple: (original count, new count, duplicates removed, grammar words removed, mixed language removed)
    """
    file_path = DEFAULT_DATA_ROOT / dataset / "raw" / "specific_replacements.py"
    
    # Read replacements dictionary
    replacements = read_replacements_file(file_path)
    if not replacements:
        return 0, 0, 0, 0, 0
    
    original_count = len(replacements)
    logger.info(f"Dataset {dataset} dictionary contains {original_count} entries")
    
    # Check duplicates (values with same key)
    key_to_values = {}
    duplicate_values = set()
    
    for key, value in replacements.items():
        if key in key_to_values:
            # Keep the first value, mark others as duplicates
            duplicate_values.add(value)
            logger.info(f"Found duplicate entry: '{key}': '{value}' with '{key}': '{key_to_values[key]}'")
        else:
            key_to_values[key] = value
    
    # Check grammar words
    grammar_keys = {key for key in replacements if is_grammar_word(key)}
    for key in grammar_keys:
        logger.info(f"Found grammar word: '{key}': '{replacements[key]}'")
    
    # Check mixed languages
    mixed_language_keys = {key for key, value in replacements.items() if is_mixed_language(key, value)}
    for key in mixed_language_keys:
        logger.info(f"Found mixed language entry: '{key}': '{replacements[key]}'")
    
    # Remove all problematic entries
    keys_to_remove = grammar_keys | mixed_language_keys
    
    # Create new replacements dictionary without problematic entries
    new_replacements = {}
    for key, value in replacements.items():
        if key not in keys_to_remove and value not in duplicate_values:
            new_replacements[key] = value
    
    # Update file
    if len(new_replacements) != original_count:
        write_replacements_file(file_path, new_replacements)
    
    return (
        original_count,
        len(new_replacements),
        len(duplicate_values),
        len(grammar_keys),
        len(mixed_language_keys)
    )

def main():
    """
    Main function
    """
    global logger
    parser = argparse.ArgumentParser(description="Check and update selected replacement dictionaries in place")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset IDs to process")
    args = parser.parse_args()
    logger = Logger(str(DEFAULT_LOG_ROOT / "replacements_check" / "check_replacements.log"))
    datasets = args.datasets
    
    total_stats = {
        "original_count": 0,
        "new_count": 0,
        "duplicate_removed": 0,
        "grammar_removed": 0,
        "mixed_removed": 0
    }
    
    logger.info(f"Starting to check {len(datasets)} datasets' replacement dictionaries")
    
    for dataset in datasets:
        logger.info(f"Processing dataset: {dataset}")
        
        # Check if directory exists
        if not (DEFAULT_DATA_ROOT / dataset / "raw").is_dir():
            logger.warning(f"Dataset {dataset} directory does not exist, skipping")
            continue
        
        # Check and fix
        stats = check_and_fix_replacements(dataset)
        
        # Update total stats
        total_stats["original_count"] += stats[0]
        total_stats["new_count"] += stats[1]
        total_stats["duplicate_removed"] += stats[2]
        total_stats["grammar_removed"] += stats[3]
        total_stats["mixed_removed"] += stats[4]
        
        logger.info(
            f"Dataset {dataset} processing completed: original entries {stats[0]}, new entries {stats[1]}, "
            f"duplicates removed {stats[2]}, grammar words removed {stats[3]}, mixed language removed {stats[4]}"
        )
    
    # Summary
    logger.info(
        f"All datasets processed: total original entries {total_stats['original_count']}, total new entries {total_stats['new_count']}, "
        f"total duplicates removed {total_stats['duplicate_removed']}, total grammar words removed {total_stats['grammar_removed']}, "
        f"total mixed language removed {total_stats['mixed_removed']}"
    )
    
    print(f"Total problematic entries removed: {total_stats['original_count'] - total_stats['new_count']}")

if __name__ == "__main__":
    main()
