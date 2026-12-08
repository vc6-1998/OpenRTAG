import os
import re
import random
from pathlib import Path
import numpy as np
import torch
import networkx as nx
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.path import atomic_output

# Resolve shared resource directories (project root sibling folders).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SHARED_ROOT = _PROJECT_ROOT.parent
_HUGGINGFACE_ROOT = _SHARED_ROOT / "huggingface"
_NLTK_ROOT = _SHARED_ROOT / "nltk_data"

# Trie tree implementation for efficient multi-pattern matching
class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False
        self.original_term = None

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word, original_term=None):
        """Insert a word into the trie"""
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.is_end_of_word = True
        node.original_term = original_term or word

    def search_in_text(self, text):
        """Find all occurrences of trie words in text with their positions"""
        matches = []
        text_lower = text.lower()

        # For each possible starting position in the text
        for i in range(len(text_lower)):
            node = self.root
            j = i

            # Match trie nodes as far as possible
            while j < len(text_lower) and text_lower[j] in node.children:
                node = node.children[text_lower[j]]
                j += 1

                # If this is a complete word, check word boundaries
                if node.is_end_of_word:
                    # Check word boundaries (non-alphanumeric character)
                    is_start = (i == 0 or not text_lower[i-1].isalnum())
                    is_end = (j == len(text_lower) or not text_lower[j].isalnum())

                    if is_start and is_end:
                        matches.append((i, j, node.original_term))

        return matches

class BaseUndesirableData:
    """Base class for all undesirable data generation methods."""

    def __init__(self, dataset, args, logger, *, prepare_text=True):
        """
        Initialize the base undesirable data class.
        
        Args:
            dataset: The dataset object containing graph data
            args: Arguments containing parameters for data generation
            logger: Logger object for logging information
        """
        self.dataset = dataset
        self.args = args
        self.logger = logger
        self.num_nodes = dataset.num_node
        self.num_edges = dataset.num_edge
        self.num_classes = dataset.num_classes

        # Load data
        self.texts = dataset.texts
        self.edge_index = np.stack([dataset.edge.row, dataset.edge.col], axis=0)
        self.labels = dataset.y.numpy() if torch.is_tensor(dataset.y) else dataset.y

        # Create necessary directories
        self.processed_dir = os.path.join(dataset.root, 'processed')
        os.makedirs(self.processed_dir, exist_ok=True)

        if prepare_text:
            self._prepare_text_resources()

    def _prepare_text_resources(self):
        try:
            import nltk
            import nlpaug.augmenter.char as nac
            import nlpaug.augmenter.word as naw
            import spacy
            from nltk.tokenize import sent_tokenize
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"Text scenario generation needs {exc.name!r}. Install requirements-text.txt."
            ) from exc

        nltk_root = str(_NLTK_ROOT)
        if _NLTK_ROOT.exists() and nltk_root not in nltk.data.path:
            nltk.data.path.append(nltk_root)
        try:
            sent_tokenize("OpenRTAG.")
        except LookupError as exc:
            raise RuntimeError(
                "NLTK sentence tokenizer data is missing. Run "
                "`python -m nltk.downloader punkt_tab` before generating text scenarios."
            ) from exc

        self.nlp = self._load_spacy_model(spacy)

        # Initialize augmenters
        self.spell_error_aug = nac.KeyboardAug(aug_char_min=1, aug_char_max=3, aug_word_p=0.3)
        self.random_char_aug = nac.RandomCharAug(aug_char_min=1, aug_char_max=3, aug_word_p=0.3)

        bert_model_path = str(_HUGGINGFACE_ROOT / "bert-base-uncased") if (_HUGGINGFACE_ROOT / "bert-base-uncased").exists() else None
        if bert_model_path is not None:
            try:
                self.word_insert_aug = naw.ContextualWordEmbsAug(
                    model_path=bert_model_path,
                    action="insert",
                    aug_p=0.3,
                )
                self.logger.info(f"Loaded ContextualWordEmbsAug model from: {bert_model_path}")
            except Exception as e:
                self.logger.warning(f"Failed to initialize ContextualWordEmbsAug: {e}")
                self.word_insert_aug = None
        else:
            self.logger.warning("BERT model path not found; skip ContextualWordEmbsAug initialization.")
            self.word_insert_aug = None

        # Initialize dictionaries for dataset if available
        if hasattr(self.dataset, 'class_name'):
            try:
                self.redundant_sentences = self._load_redundant_sentences()
                self.replacements = self._load_replacements()
                # Initialize trie tree
                self._init_automaton()
            except:
                self.logger.warning(f"Failed to load redundant sentences or replacements for {self.dataset.name} dataset")
                self.redundant_sentences = []
                self.replacements = {}
                self._trie = None
        else:
            self.redundant_sentences = []
            self.replacements = {}
            self._trie = None

    def _load_spacy_model(self, spacy):
        """Load spaCy model from shared folders first, then package names, then blank pipeline."""
        path_candidates = [
            _HUGGINGFACE_ROOT / "en_core_web_md",
            _HUGGINGFACE_ROOT / "en_core_web_sm",
        ]

        for model_path in path_candidates:
            if model_path.exists():
                try:
                    self.logger.info(f"Trying spaCy model path: {model_path}")
                    return spacy.load(str(model_path))
                except Exception as e:
                    self.logger.warning(f"Failed to load spaCy model from path {model_path}: {e}")

        for model_name in ("en_core_web_md", "en_core_web_sm"):
            try:
                self.logger.info(f"Trying spaCy model package: {model_name}")
                return spacy.load(model_name)
            except Exception as e:
                self.logger.warning(f"Failed to load spaCy package {model_name}: {e}")

        self.logger.warning("Falling back to spaCy blank('en') + sentencizer.")
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp

    def _ensure_str(self, text):
        """Convert text to a standard Python string type if it's not already."""
        if hasattr(text, 'item'):
            return text.item()
        elif not isinstance(text, str):
            return str(text)
        return text

    def _load_redundant_sentences(self):
        """Load redundant sentences for dataset."""
        try:
            # read data from file
            redundant_sentences_path = os.path.join(self.dataset.raw_dir, 'redundant_sentences.py')
            if not os.path.exists(redundant_sentences_path):
                self.logger.warning(f"Redundant sentences file not found: {redundant_sentences_path}")
                return []

            local_vars = {}
            with open(redundant_sentences_path, 'r', encoding='utf-8') as f:
                code = f.read()
            exec(code, {}, local_vars)

            # get the variable name of the redundant sentences
            sentences_var_name = "redundant_sentences"
            if sentences_var_name in local_vars:
                return local_vars[sentences_var_name]
            else:
                self.logger.warning(f"Variable {sentences_var_name} not found in redundant sentences file")
                return []
        except Exception as e:
            self.logger.warning(f"Could not load redundant sentences: {e}")
            return []

    def _load_replacements(self):
        """Load domain-specific word replacements for dataset."""
        try:
            # read data from file
            replacements_path = os.path.join(self.dataset.raw_dir, 'specific_replacements.py')
            if not os.path.exists(replacements_path):
                self.logger.warning(f"Specific replacements file not found: {replacements_path}")
                return {}

            local_vars = {}
            with open(replacements_path, 'r', encoding='utf-8') as f:
                code = f.read()
            exec(code, {}, local_vars)

            # check if there is a specific replacement dictionary for the dataset
            domain_var_name = "domain_specific_replacements"
            if domain_var_name in local_vars:
                return local_vars[domain_var_name]
            else:
                self.logger.warning(f"Variable {domain_var_name} not found in specific replacements file")
                return {}
        except Exception as e:
            self.logger.warning(f"Could not load specific replacements: {e}")
            return {}

    def _create_directory(self, scene, problem):
        """Create directory for storing generated data."""
        dir_path = os.path.join(self.processed_dir, scene, problem)
        os.makedirs(dir_path, exist_ok=True)
        return dir_path

    def _save_numpy(self, dir_path, filename, data):
        """Save numpy array to file."""
        file_path = os.path.join(dir_path, filename)
        with atomic_output(file_path, "wb") as output:
            np.save(output, data)
        self.logger.info(f"Saved {filename} to {file_path}")

    def _analyze_text_sentences(self, text):
        """Analyze sentences in a text using spacy."""
        text = self._ensure_str(text)
        doc = self.nlp(text)
        sentences = list(doc.sents)
        return doc, sentences

    def _remove_subject_or_predicate(self, text, ratio=0.5):
        """Remove subject or predicate from sentences in text."""
        text = self._ensure_str(text)
        doc = self.nlp(text)
        sentences = list(doc.sents)
        result_sentences = []

        for sent in sentences:
            # Skip very short sentences
            if len(sent.text.split()) <= 3:
                result_sentences.append(sent.text)
                continue

            # Choose to remove subject or predicate
            if random.random() < ratio:
                # Remove subject
                subj_removed = False
                for token in sent:
                    if token.dep_ in ['nsubj', 'nsubjpass']:
                        # Keep the sentence but remove the subject
                        subj_text = ' '.join([t.text for t in token.subtree])
                        result_sentences.append(sent.text.replace(subj_text, ''))
                        subj_removed = True
                        break
                if not subj_removed:
                    result_sentences.append(sent.text)
            else:
                # Remove predicate (root verb)
                pred_removed = False
                for token in sent:
                    if token.dep_ == 'ROOT' and token.pos_ == 'VERB':
                        # Keep the sentence but remove the predicate
                        result_sentences.append(sent.text.replace(' ' + token.text + ' ', ' '))
                        pred_removed = True
                        break
                if not pred_removed:
                    result_sentences.append(sent.text)

        return ' '.join(result_sentences)

    def _add_spelling_errors(self, text, ratio=0.3):
        """Add spelling errors to text with explicit ratio control."""
        text = self._ensure_str(text)
        words = text.split()
        if not words:
            return text

        ratio = float(np.clip(ratio, 0.0, 1.0))
        candidate_indices = [i for i, w in enumerate(words) if len(w) > 3 and any(ch.isalpha() for ch in w)]
        if not candidate_indices:
            return text

        target = max(1, int(len(candidate_indices) * ratio)) if ratio > 0 else 0
        if target <= 0:
            return text

        mutate_indices = random.sample(candidate_indices, min(target, len(candidate_indices)))
        letters = "abcdefghijklmnopqrstuvwxyz"

        for idx in mutate_indices:
            word = words[idx]
            alpha_pos = [i for i, ch in enumerate(word) if ch.isalpha()]
            if not alpha_pos:
                continue
            op = random.choice(["swap", "delete", "replace", "insert"])

            if op == "swap" and len(alpha_pos) >= 2:
                p = random.choice(alpha_pos[:-1])
                chars = list(word)
                chars[p], chars[p + 1] = chars[p + 1], chars[p]
                word = ''.join(chars)
            elif op == "delete" and len(word) > 4:
                p = random.choice(alpha_pos)
                word = word[:p] + word[p + 1:]
            elif op == "replace":
                p = random.choice(alpha_pos)
                repl = random.choice(letters)
                if word[p].isupper():
                    repl = repl.upper()
                word = word[:p] + repl + word[p + 1:]
            elif op == "insert":
                p = random.choice(alpha_pos)
                ins = random.choice(letters)
                if word[p].isupper():
                    ins = ins.upper()
                word = word[:p] + ins + word[p:]

            words[idx] = word

        return ' '.join(words)

    def _add_oov_terms(self, text, ratio=0.2):
        """Add out-of-vocabulary terms to text."""
        text = self._ensure_str(text)
        words = text.split()
        result = []

        # Greek letters and some ASCII uncommon characters
        greek_chars = 'αβγδεζηθικλμνξπρστυφχψω'
        special_chars = '#@$%&*^{}[]<>/\\|~`+='
        oov_chars = greek_chars + special_chars

        for word in words:
            if random.random() < ratio and len(word) > 2:
                # Create OOV by replacing characters with uncommon ones
                oov_word = ''.join([c if random.random() > 0.3 else random.choice(oov_chars) for c in word])
                result.append(oov_word)
            else:
                result.append(word)

        return ' '.join(result)

    def _add_redundant_sentences(self, text, label, num_sentences=2):
        """Add redundant sentences to text."""
        text = self._ensure_str(text)
        if self.redundant_sentences:
            # Random selection from the unified redundant_sentences list
            selected = random.sample(self.redundant_sentences, min(num_sentences, len(self.redundant_sentences)))
            return text + ' ' + ' '.join(selected)
        else:
            # Fallback to generic redundant sentences if none are loaded
            generic_sentences = [
                "This topic has been studied extensively in the literature.",
                "Many researchers have explored this area in recent years.",
                "Various approaches have been proposed to address this problem.",
                "Further research is needed in this direction.",
                "The field continues to evolve with new discoveries."
            ]
            selected = random.sample(generic_sentences, min(num_sentences, len(generic_sentences)))
            return text + ' ' + ' '.join(selected)

    def _init_automaton(self):
        """
        Initialize a Trie data structure for efficient term searching.
        """
        if not self.replacements:
            self._trie = None
            return

        # Create the trie tree
        self._trie = Trie()

        # Insert all terms into the trie (lowercase for matching)
        for term in self.replacements:
            self._trie.insert(term.lower(), term)

        self.logger.info(f"Initialized Trie tree with {len(self.replacements)} terms")

    def _replace_domain_specific_terms(self, text, ratio=0.5):
        """Replace domain-specific terms with more general ones based on the given ratio using Trie-based search."""
        text = self._ensure_str(text)
        if not self.replacements or not self._trie:
            return text

        # Preprocess text
        processed_text = text

        # Find all matches using Trie
        matches = self._trie.search_in_text(processed_text)

        # If no matches found, return original text
        if not matches:
            return text

        # Select terms to replace based on ratio
        num_to_replace = max(1, int(len(matches) * ratio))
        # Sort matches by position to prevent overlapping replacements
        matches.sort()
        # Randomly select non-overlapping matches to replace
        selected_matches = []
        available_matches = matches.copy()

        while len(selected_matches) < num_to_replace and available_matches:
            # Randomly select a match
            match_idx = random.randint(0, len(available_matches) - 1)
            selected_match = available_matches.pop(match_idx)

            # Check if it overlaps with already selected matches
            overlap = False
            for existing_match in selected_matches:
                if not (selected_match[1] <= existing_match[0] or selected_match[0] >= existing_match[1]):
                    overlap = True
                    break

            if not overlap:
                selected_matches.append(selected_match)

        # Replace selected matches
        result = processed_text
        # Replace from end to start to avoid position shifts
        for start_idx, end_idx, original_term in sorted(selected_matches, reverse=True):
            replacement = self.replacements[original_term]

            # Replace text
            result = result[:start_idx] + replacement + result[end_idx:]

        # Fix grammar issues that may occur after replacement
        result = self._fix_grammar(result)

        return result

    def _fix_grammar(self, text):
        """Fix common grammar issues in text, especially after domain-specific term replacement."""
        text = self._ensure_str(text)

        # Parse the text with spaCy to analyze grammar
        doc = self.nlp(text)

        # Break down into sentences to process separately
        sentences = []
        for sent in doc.sents:
            sent_text = sent.text

            # Fix article issues - check for "a" or "an" followed by plural or uncountable nouns
            article_fix_patterns = [
                # "a" followed by plural
                (r'\b([Aa]) (some|many|several|various|different) ', r'\1 '),
                (r'\b([Aa][Nn]) (some|many|several|various|different) ', r'\1 '),
                # Fix "a" followed by plural nouns ending with 's'
                (r'\b([Aa]n?) (\w+[^aeiou]s\b)', r'some \2'),
                (r'\b([Aa]n?) (\w+[aeiou]s\b)', r'some \2'),
                # Fix "a" vs "an" issues
                (r'\b[Aa] ([aeiouAEIOU][a-zA-Z]*)\b', r'an \1'),
                (r'\b[Aa]n ([bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ][a-zA-Z]*)\b', r'a \1')
            ]

            for pattern, replacement in article_fix_patterns:
                sent_text = re.sub(pattern, replacement, sent_text)

            # Fix determiner-noun agreement
            # This uses spaCy's dependency parsing to find determiner-noun pairs
            for token in sent:
                # Check if this is a determiner (a, an, the, this, that, etc.)
                if token.dep_ == 'det' and token.head.pos_ == 'NOUN':
                    det_text = token.text.lower()
                    noun = token.head

                    # Handle "some steps" specifically - common case from domain replacements
                    if det_text in ['a', 'an'] and token.head.text == 'steps':
                        span_text = text[token.idx:token.idx+len(token.text)]
                        sent_text = sent_text.replace(f"{span_text} steps", "some steps", 1)

                    # Fix "this" or "that" with plural nouns
                    if det_text in ['this', 'that'] and noun.tag_ == 'NNS':
                        # Get exact span to replace
                        span_text = text[token.idx:token.idx+len(token.text)]
                        # Replace with appropriate determiner
                        if det_text == 'this':
                            sent_text = sent_text.replace(span_text, 'these', 1)
                        else:  # that
                            sent_text = sent_text.replace(span_text, 'those', 1)

            # Fix subject-verb agreement issues
            # Find sentences where plural noun is followed by singular verb or vice versa
            for token in sent:
                if token.dep_ == 'nsubj' and token.head.pos_ == 'VERB':
                    noun = token
                    verb = token.head

                    # Check for plural noun + singular verb mismatch (common after replacements)
                    if noun.tag_ == 'NNS' and verb.tag_ in ['VBZ']:
                        # Requires more complex handling, but at minimum we can detect it
                        # Here we look for "[noun] is" pattern and replace with "[noun] are"
                        if verb.text.lower() == 'is':
                            sent_text = re.sub(r'(\w+s) is\b', r'\1 are', sent_text)

                    # Check for singular noun + plural verb mismatch
                    elif noun.tag_ in ['NN', 'NNP'] and verb.tag_ == 'VBP':
                        # Here we look for "[noun] are" pattern and replace with "[noun] is"
                        if verb.text.lower() == 'are':
                            sent_text = re.sub(r'(\w+[^s]) are\b', r'\1 is', sent_text)

            # Fix hanging determiners (determiners with no noun)
            det_hanging_patterns = [
                (r'\b([Tt]he|[Aa]|[Aa]n) (?!(is|are|were|was|be|being|been|to|and|or|that|which|who|whom|whose))\b([^a-zA-Z0-9]+)', r'')
            ]

            for pattern, replacement in det_hanging_patterns:
                sent_text = re.sub(pattern, replacement, sent_text)

            # Add sentence to the list
            sentences.append(sent_text)

        # Join sentences back together
        fixed_text = ' '.join(sentences)

        # Perform final cleanups
        # Remove double spaces
        fixed_text = re.sub(r' {2,}', ' ', fixed_text)
        # Fix common issues with punctuation
        fixed_text = re.sub(r' \.', '.', fixed_text)
        fixed_text = re.sub(r' ,', ',', fixed_text)

        return fixed_text

    def _truncate_text(self, text, keep_ratio=0.5):
        """Truncate text to keep only a portion of it."""
        text = self._ensure_str(text)
        words = text.split()
        keep_count = max(1, int(len(words) * keep_ratio))
        return ' '.join(words[:keep_count])

    def _sample_node_indices(self, node_ratio):
        """Sample node indices according to node_ratio with robust bounds."""
        ratio = float(np.clip(node_ratio, 0.0, 1.0))
        count = int(self.num_nodes * ratio)
        if ratio > 0 and count == 0:
            count = 1
        if count <= 0:
            return np.array([], dtype=np.int64)
        return np.random.choice(self.num_nodes, count, replace=False)

    def generate(self):
        """Generate the undesirable dataset. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement the generate method")


class SparsityData(BaseUndesirableData):
    """Class for generating datasets with sparsity issues."""

    def generate_text_sparsity(self, save=False):
        """Generate graph-aware text sparsity by deleting pivotal words/sentences first."""
        from nltk.tokenize import sent_tokenize

        node_ratio = float(np.clip(self.args.node_ratio, 0.0, 1.0))
        mod_ratio = float(np.clip(self.args.modify_ratio, 0.0, 1.0))

        modified_texts = self.texts.copy()
        text_mask = np.ones(self.num_nodes)
        indices = self._sample_node_indices(node_ratio)
        text_mask[indices] = 0

        if not hasattr(self, "_sparsity_adj"):
            self._sparsity_adj = [set() for _ in range(self.num_nodes)]
            for src, dst in self.edge_index.T:
                s = int(src)
                d = int(dst)
                if s == d:
                    continue
                self._sparsity_adj[s].add(d)
                self._sparsity_adj[d].add(s)

        token_pattern = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b")

        def _extract_tokens(raw_text):
            txt = self._ensure_str(raw_text).lower()
            return token_pattern.findall(txt)

        if not hasattr(self, "_sparsity_vec"):
            clean_texts = [self._ensure_str(t) for t in self.texts]
            vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=15000)
            mat = vec.fit_transform(clean_texts)
            self._sparsity_vec = vec
            self._sparsity_tfidf = mat
            feat_names = np.array(vec.get_feature_names_out())

            class_token_rank = {}
            for c in range(self.num_classes):
                cls_idx = np.where(self.labels == c)[0]
                if len(cls_idx) == 0:
                    class_token_rank[c] = {}
                    continue
                mean_vec = np.asarray(mat[cls_idx].mean(axis=0)).ravel()
                order = np.argsort(mean_vec)[::-1]
                top_ids = [i for i in order[:320] if mean_vec[i] > 0]
                toks = [feat_names[i] for i in top_ids]
                denom = max(1, len(toks))
                class_token_rank[c] = {tok: (denom - rid) / denom for rid, tok in enumerate(toks)}

            self._sparsity_class_token_rank = class_token_rank
            self._sparsity_node_token_sets = [set(_extract_tokens(t)) for t in clean_texts]

        class_token_rank = self._sparsity_class_token_rank
        node_token_sets = self._sparsity_node_token_sets

        removed_token_total = 0
        removed_sent_total = 0
        truncated_total = 0
        emptied_total = 0

        for idx in indices:
            idx = int(idx)
            original_text = self._ensure_str(modified_texts[idx])
            if not original_text.strip():
                modified_texts[idx] = ""
                emptied_total += 1
                continue

            node_label = int(self.labels[idx])
            neighbors = list(self._sparsity_adj[idx])
            same_neighbors = [n for n in neighbors if int(self.labels[n]) == node_label]
            diff_neighbors = [n for n in neighbors if int(self.labels[n]) != node_label]

            toks = _extract_tokens(original_text)
            uniq_toks = list(dict.fromkeys(toks))
            scored = []
            for tok in uniq_toks:
                if len(tok) < 4:
                    continue
                cls_score = class_token_rank.get(node_label, {}).get(tok, 0.0)
                same_cover = 0.0
                if same_neighbors:
                    same_cover = float(np.mean([1.0 if tok in node_token_sets[n] else 0.0 for n in same_neighbors]))
                diff_cover = 0.0
                if diff_neighbors:
                    diff_cover = float(np.mean([1.0 if tok in node_token_sets[n] else 0.0 for n in diff_neighbors]))
                importance = 0.7 * cls_score + 0.3 * (same_cover - diff_cover)
                if importance > 0:
                    scored.append((tok, importance))
            scored.sort(key=lambda x: x[1], reverse=True)

            # Token-level deletion: remove pivotal words first.
            target_token_drop = int((0.18 + 0.62 * mod_ratio) * max(1, len(scored)))
            target_token_drop = max(1 if mod_ratio > 0 else 0, target_token_drop)
            pivotal_words = [w for w, _ in scored[:target_token_drop]]

            working_text = original_text
            removed_now = 0
            for w in pivotal_words:
                pattern = rf"\b{re.escape(w)}\b"
                new_text, num_subs = re.subn(pattern, "", working_text, flags=re.IGNORECASE)
                if num_subs > 0:
                    working_text = new_text
                    removed_now += 1
            removed_token_total += removed_now

            # Sentence-level deletion: drop sentences carrying more pivotal words.
            try:
                sentences = sent_tokenize(working_text)
            except Exception:
                sentences = [working_text]

            if len(sentences) > 1:
                sentence_scores = []
                pivot_set = set(pivotal_words)
                for sid, sent in enumerate(sentences):
                    stoks = set(_extract_tokens(sent))
                    score = len(stoks & pivot_set)
                    sentence_scores.append((sid, score))
                sentence_scores.sort(key=lambda x: x[1], reverse=True)

                remove_sent = int((0.20 + 0.55 * mod_ratio) * len(sentences))
                remove_sent = min(max(0, remove_sent), len(sentences) - 1)
                drop_ids = {sid for sid, _ in sentence_scores[:remove_sent] if _ > 0 or mod_ratio >= 0.5}
                kept = [s for sid, s in enumerate(sentences) if sid not in drop_ids]
                if kept:
                    working_text = " ".join(kept).strip()
                    removed_sent_total += len(drop_ids)

            # Global truncation after targeted deletions.
            if working_text:
                keep_ratio = max(0.12, 0.72 - 0.35 * mod_ratio)
                if random.random() < (0.55 + 0.35 * mod_ratio):
                    working_text = self._truncate_text(working_text, keep_ratio)
                    truncated_total += 1

            # Degree-aware emptying to intensify sparsity on fragile nodes, but
            # keep most samples partially readable instead of fully blanking them.
            degree = len(self._sparsity_adj[idx])
            low_degree_bonus = 1.0 / max(1.0, float(degree) + 1.0)
            empty_prob = min(0.02 + 0.16 * mod_ratio + 0.18 * low_degree_bonus, 0.45)
            if random.random() < empty_prob:
                working_text = ""
                emptied_total += 1

            # Guarantee changed samples.
            if working_text == original_text:
                fallback_keep = max(0.05, 0.35 - 0.25 * mod_ratio)
                working_text = self._truncate_text(original_text, fallback_keep)
                truncated_total += 1

            # Preserve very short texts instead of clearing them again. This
            # keeps sparsity strong while avoiding unrealistically many blanks.

            modified_texts[idx] = working_text

        # Save the results
        if save:
            dir_path = self._create_directory('sparsity', 'text')
            # self._save_numpy(dir_path, f'text_mask_{node_ratio}_{mod_ratio}.npy', text_mask)
            self._save_numpy(dir_path, f'x_text_{node_ratio}_{mod_ratio}.npy',
                             modified_texts)
            self.logger.info(
                f"Generated text sparsity (graph-aware) with node_ratio={node_ratio}, modify_ratio={mod_ratio}, "
                f"selected_nodes={len(indices)}, removed_pivotal_tokens={removed_token_total}, "
                f"removed_sentences={removed_sent_total}, truncated_nodes={truncated_total}, emptied_nodes={emptied_total}"
            )

        return text_mask, modified_texts

    def generate_structure_sparsity(self):
        """Generate structure sparsity by removing edges."""
        edge_ratio = self.args.edge_ratio

        # Delete homophily edge
        edges = torch.tensor(self.edge_index.T)
        sorted_edges = np.sort(edges, axis=1)
        _, unique_idx = np.unique(sorted_edges, axis=0, return_index=True)
        unique_edges = edges[unique_idx]
        num_edges = len(unique_edges)
        homo_edge_index = []
        hete_edge_index = []
        for edge in unique_edges:
            node1, node2 = edge.tolist()
            if self.labels[node1] == self.labels[node2]:
                homo_edge_index.append([node1, node2])
            else:
                hete_edge_index.append([node1, node2])

        homo_edge_index = torch.tensor(homo_edge_index)
        hete_edge_index = torch.tensor(hete_edge_index)
        homo_edges = homo_edge_index.shape[0]
        random_indices = torch.randperm(homo_edges)
        shuffled_edge_index = homo_edge_index[random_indices]
        new_edge_index = shuffled_edge_index[:max(1, (homo_edges - int(num_edges * edge_ratio)))]
        print(new_edge_index.shape)
        new_edge_index = torch.concat((new_edge_index, hete_edge_index), dim=0)
        new_edge_index = torch.concat((new_edge_index, torch.flip(new_edge_index, dims=[1])), dim=0)  # 转换为无向图
        new_edge_index = torch.unique(new_edge_index, dim=0).t()

        # Calculate how many edges to keep
        # keep_edge_count = int(self.num_edges * (1 - edge_ratio) / 2)

        # Randomly select edges to keep
        # edges = self.edge_index.T
        # sorted_edges = np.sort(edges, axis=1)
        # _, unique_idx = np.unique(sorted_edges, axis=0, return_index=True)
        # unique_edges = edges[unique_idx].T
        # indices = np.random.permutation(unique_edges.shape[1])[:keep_edge_count]
        # new_edge_index = unique_edges[:, indices]

        # Save the results
        dir_path = self._create_directory('sparsity', 'structure')
        self._save_numpy(dir_path, f'edge_index_{edge_ratio}.npy', new_edge_index)

        self.logger.info(
            f"Generated structure sparsity with edge removal ratio {edge_ratio}"
        )
        return new_edge_index

    def generate_label_sparsity(self):
        """Generate label sparsity by removing high-impact labels within each class."""
        node_ratio = float(np.clip(self.args.node_ratio, 0.0, 1.0))

        label_mask = np.ones(self.num_nodes)
        modified_labels = self.labels.copy()

        # Build undirected neighborhood cache.
        if not hasattr(self, "_label_sparsity_adj"):
            self._label_sparsity_adj = [set() for _ in range(self.num_nodes)]
            for src, dst in self.edge_index.T:
                s = int(src)
                d = int(dst)
                if s == d:
                    continue
                self._label_sparsity_adj[s].add(d)
                self._label_sparsity_adj[d].add(s)

        # Graph-aware importance: prefer removing class-anchor labels
        # (high homophily + high degree), which usually hurts supervision more.
        degree = np.array([len(self._label_sparsity_adj[i]) for i in range(self.num_nodes)], dtype=np.float32)
        max_degree = float(max(1.0, degree.max()))
        degree_norm = np.log1p(degree) / np.log1p(max_degree)

        boundary = np.zeros(self.num_nodes, dtype=np.float32)
        homophily = np.zeros(self.num_nodes, dtype=np.float32)
        for i in range(self.num_nodes):
            nbrs = list(self._label_sparsity_adj[i])
            if not nbrs:
                continue
            nbr_labels = self.labels[nbrs]
            same_frac = float(np.mean(nbr_labels == self.labels[i]))
            homophily[i] = same_frac
            boundary[i] = 1.0 - same_frac

        # Keep class-balanced sparsity: same removal ratio per class,
        # but remove the most influential labels first.
        removed_nodes = []
        for c in range(self.num_classes):
            class_indices = np.where(self.labels == c)[0]
            remove_count = int(len(class_indices) * node_ratio)
            if remove_count <= 0:
                continue

            class_score = (
                0.60 * homophily[class_indices] +
                0.35 * degree_norm[class_indices] +
                0.05 * (1.0 - boundary[class_indices])
            )
            # Tie-break with tiny random jitter while preserving seed determinism.
            jitter = np.random.uniform(0.0, 1e-6, size=len(class_indices))
            order = np.argsort(-(class_score + jitter))
            remove_indices = class_indices[order[:remove_count]]

            label_mask[remove_indices] = 0
            modified_labels[remove_indices] = -1
            removed_nodes.extend(remove_indices.tolist())

        # Save the results
        dir_path = self._create_directory('sparsity', 'label')
        # self._save_numpy(dir_path, f'label_mask_{node_ratio}.npy', label_mask)
        self._save_numpy(dir_path, f'y_{node_ratio}.npy', modified_labels)

        removed_count = int(np.sum(label_mask == 0))
        self.logger.info(
            f"Generated label sparsity (graph-aware) with node_ratio={node_ratio}, "
            f"removed_nodes={removed_count}, kept_nodes={self.num_nodes - removed_count}"
        )
        return label_mask, modified_labels

    def generate_text_label_sparsity(self):
        """Generate combined text and label sparsity."""
        # First generate text sparsity
        text_mask, modified_texts = self.generate_text_sparsity()

        # Then generate label sparsity, but ensure we modify the same nodes
        node_ratio = self.args.node_ratio

        # Create mask based on the same nodes as text sparsity
        label_mask = text_mask.copy()
        indices = np.where(label_mask == 0)[0]

        # Modify labels for the same nodes
        modified_labels = self.labels.copy()
        for idx in indices:
            modified_labels[idx] = -1  # Set removed labels to -1

        # Save combined results
        dir_path = self._create_directory('sparsity', 'text_label')
        mod_ratio = self.args.modify_ratio

        self._save_numpy(dir_path, f'text_mask_{node_ratio}_{mod_ratio}.npy',
                         text_mask)
        self._save_numpy(dir_path, f'x_text_{node_ratio}_{mod_ratio}.npy',
                         modified_texts)
        self._save_numpy(dir_path, f'label_mask_{node_ratio}_{mod_ratio}.npy',
                         label_mask)
        self._save_numpy(dir_path, f'y_{node_ratio}_{mod_ratio}.npy',
                         modified_labels)

        self.logger.info(f"Generated combined text and label sparsity")
        return text_mask, modified_texts, label_mask, modified_labels

    def generate(self):
        """Generate all sparsity datasets."""
        self.logger.info("Generating sparsity datasets...")

        # Generate structure sparsity
        self.generate_structure_sparsity()

        # Generate text sparsity (text-only artifacts for text_* scenarios)
        self.generate_text_sparsity(save=True)

        # Generate text + label sparsity
        self.generate_text_label_sparsity()

        # Generate label sparsity
        self.generate_label_sparsity()

        self.logger.info("Completed sparsity dataset generation")


class NoiseData(BaseUndesirableData):
    """Class for generating datasets with noise issues."""

    def generate_text_noise(self, save=False):
        """Generate graph-aware semantic noise with light surface corruption."""
        from nltk.tokenize import sent_tokenize

        node_ratio = float(np.clip(self.args.node_ratio, 0.0, 1.0))
        mod_ratio = float(np.clip(self.args.modify_ratio, 0.0, 1.0))

        text_mask = np.ones(self.num_nodes)
        indices = self._sample_node_indices(node_ratio)
        text_mask[indices] = 0
        modified_texts = self.texts.copy()

        if not hasattr(self, "_noise_adj"):
            self._noise_adj = [set() for _ in range(self.num_nodes)]
            for src, dst in self.edge_index.T:
                s = int(src)
                d = int(dst)
                if s == d:
                    continue
                self._noise_adj[s].add(d)
                self._noise_adj[d].add(s)

        token_pattern = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b")

        def _extract_tokens(raw_text):
            txt = self._ensure_str(raw_text).lower()
            return token_pattern.findall(txt)

        if not hasattr(self, "_noise_vec"):
            clean_texts = [self._ensure_str(t) for t in self.texts]
            vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=15000)
            mat = vec.fit_transform(clean_texts)
            self._noise_vec = vec
            self._noise_tfidf = mat
            feat_names = np.array(vec.get_feature_names_out())

            class_top_tokens = {}
            class_token_rank = {}
            class_indices = {}
            class_sentence_bank = {}

            for c in range(self.num_classes):
                cls_idx = np.where(self.labels == c)[0]
                class_indices[c] = cls_idx.astype(np.int64)
                if len(cls_idx) == 0:
                    class_top_tokens[c] = []
                    class_token_rank[c] = {}
                    class_sentence_bank[c] = []
                    continue

                mean_vec = np.asarray(mat[cls_idx].mean(axis=0)).ravel()
                order = np.argsort(mean_vec)[::-1]
                top_ids = [i for i in order[:320] if mean_vec[i] > 0]
                toks = [feat_names[i] for i in top_ids]
                class_top_tokens[c] = toks
                denom = max(1, len(toks))
                class_token_rank[c] = {tok: (denom - rid) / denom for rid, tok in enumerate(toks)}

                sentence_pool = []
                sample_size = min(400, len(cls_idx))
                sampled_nodes = np.random.choice(cls_idx, sample_size, replace=False)
                for node_id in sampled_nodes:
                    node_text = clean_texts[int(node_id)].strip()
                    if not node_text:
                        continue
                    try:
                        sents = sent_tokenize(node_text)
                    except Exception:
                        sents = [node_text]
                    for sent in sents:
                        sent = str(sent).strip()
                        wc = len(sent.split())
                        if 6 <= wc <= 60:
                            sentence_pool.append(sent)
                        if len(sentence_pool) >= 1000:
                            break
                    if len(sentence_pool) >= 1000:
                        break
                class_sentence_bank[c] = sentence_pool

            self._noise_class_top_tokens = class_top_tokens
            self._noise_class_token_rank = class_token_rank
            self._noise_class_indices = class_indices
            self._noise_class_sentence_bank = class_sentence_bank
            self._noise_node_token_sets = [set(_extract_tokens(t)) for t in clean_texts]

        vec = self._noise_vec
        tfidf = self._noise_tfidf
        class_top_tokens = self._noise_class_top_tokens
        class_token_rank = self._noise_class_token_rank
        class_indices = self._noise_class_indices
        class_sentence_bank = self._noise_class_sentence_bank
        node_token_sets = self._noise_node_token_sets

        def _replace_once(sentence, src, dst):
            if src == dst:
                return sentence
            return re.sub(rf"\b{re.escape(src)}\b", dst, sentence, count=1, flags=re.IGNORECASE)

        def _mean_similarity(query_vec, nbr_ids):
            if not nbr_ids:
                return 0.0
            scores = query_vec.dot(tfidf[nbr_ids].T)
            vals = np.asarray(scores.todense()).ravel()
            return float(vals.mean()) if vals.size > 0 else 0.0

        def _sample_foreign_chunk(target_class, current_idx):
            parts = []
            donor_text = ""
            sentence_pool = class_sentence_bank.get(target_class, [])
            if sentence_pool:
                sent_num = 1 if mod_ratio < 0.5 else 2
                take = min(sent_num, len(sentence_pool))
                parts.extend(random.sample(sentence_pool, take))

            donor_pool = class_indices.get(target_class, np.array([], dtype=np.int64))
            if len(donor_pool) > 0:
                for _ in range(5):
                    donor_idx = int(donor_pool[np.random.randint(0, len(donor_pool))])
                    if donor_idx == current_idx:
                        continue
                    cand_text = self._ensure_str(self.texts[donor_idx]).strip()
                    if cand_text:
                        donor_text = cand_text
                        break

            if not parts and donor_text:
                parts.append(donor_text)
            chunk = " ".join([p.strip() for p in parts if p and str(p).strip()]).strip()
            if chunk:
                max_words = max(12, int(18 + 55 * mod_ratio))
                words = chunk.split()
                if len(words) > max_words:
                    chunk = " ".join(words[:max_words])
            return chunk

        total_replaced = 0
        total_transplanted = 0
        total_surface_noised = 0

        for idx in indices:
            idx = int(idx)
            original_text = self._ensure_str(modified_texts[idx])
            if not original_text.strip():
                continue

            node_label = int(self.labels[idx])
            neighbors = list(self._noise_adj[idx])
            same_neighbors = [n for n in neighbors if int(self.labels[n]) == node_label]
            diff_neighbors = [n for n in neighbors if int(self.labels[n]) != node_label]

            toks = _extract_tokens(original_text)
            uniq_toks = list(dict.fromkeys(toks))
            scored = []
            for tok in uniq_toks:
                if len(tok) < 4:
                    continue
                cls_score = class_token_rank.get(node_label, {}).get(tok, 0.0)
                same_cover = 0.0
                if same_neighbors:
                    same_cover = float(np.mean([1.0 if tok in node_token_sets[n] else 0.0 for n in same_neighbors]))
                diff_cover = 0.0
                if diff_neighbors:
                    diff_cover = float(np.mean([1.0 if tok in node_token_sets[n] else 0.0 for n in diff_neighbors]))
                importance = 0.65 * cls_score + 0.35 * (same_cover - diff_cover)
                if importance > 0:
                    scored.append((tok, importance))
            scored.sort(key=lambda x: x[1], reverse=True)

            if diff_neighbors:
                diff_labels = [int(self.labels[n]) for n in diff_neighbors]
                uniq, cnt = np.unique(diff_labels, return_counts=True)
                confusing_class = int(uniq[int(np.argmax(cnt))])
            else:
                others = [c for c in range(self.num_classes) if c != node_label]
                confusing_class = int(random.choice(others)) if others else node_label

            cand_base = class_top_tokens.get(confusing_class, [])[:110]
            if not cand_base:
                cand_base = class_top_tokens.get(node_label, [])[:40]

            working_text = original_text
            node_vec_orig = tfidf[idx]
            orig_same = _mean_similarity(node_vec_orig, same_neighbors)
            orig_diff = _mean_similarity(node_vec_orig, diff_neighbors)

            pivot_budget = 1 + int(3 * mod_ratio)
            pivotal_words = [w for w, _ in scored[:max(1, pivot_budget)]]
            replaced_now = 0

            for pivot in pivotal_words:
                candidates = []
                if pivot in self.replacements:
                    candidates.append(self.replacements[pivot].lower())
                candidates.extend(cand_base[:35])

                seen = set()
                clean_candidates = []
                for cand in candidates:
                    c = str(cand).strip().lower()
                    if not c or c == pivot or c in seen or len(c) < 3:
                        continue
                    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", c):
                        continue
                    seen.add(c)
                    clean_candidates.append(c)

                best_text = None
                best_score = -1e9
                for cand in clean_candidates[:20]:
                    cand_text = _replace_once(working_text, pivot, cand)
                    if cand_text == working_text:
                        continue
                    cand_vec = vec.transform([cand_text])
                    cand_same = _mean_similarity(cand_vec, same_neighbors)
                    cand_diff = _mean_similarity(cand_vec, diff_neighbors)
                    score = (orig_same - cand_same) + 0.85 * (cand_diff - orig_diff)
                    if score > best_score:
                        best_score = score
                        best_text = cand_text

                if best_text is not None and best_text != working_text:
                    working_text = best_text
                    replaced_now += 1

            # Light cross-class transplant (weaker than imbalance).
            transplant_prob = min(0.20 + 0.45 * mod_ratio, 0.82)
            if random.random() < transplant_prob:
                foreign_chunk = _sample_foreign_chunk(confusing_class, idx)
                if foreign_chunk:
                    own_keep = max(0.12, 0.55 - 0.35 * mod_ratio)
                    own_part = self._truncate_text(working_text, own_keep)
                    candidates = [
                        foreign_chunk,
                        f"{foreign_chunk} {own_part}".strip(),
                        f"{own_part} {foreign_chunk}".strip(),
                    ]
                    cur_vec = vec.transform([working_text])
                    cur_same = _mean_similarity(cur_vec, same_neighbors)
                    cur_diff = _mean_similarity(cur_vec, diff_neighbors)
                    best_text = working_text
                    best_gain = -1e9
                    for cand_text in candidates:
                        ctext = str(cand_text).strip()
                        if not ctext:
                            continue
                        cand_vec = vec.transform([ctext])
                        cand_same = _mean_similarity(cand_vec, same_neighbors)
                        cand_diff = _mean_similarity(cand_vec, diff_neighbors)
                        gain = (cur_same - cand_same) + 0.85 * (cand_diff - cur_diff)
                        if gain > best_gain:
                            best_gain = gain
                            best_text = ctext
                    if best_text != working_text and best_gain > -0.02:
                        working_text = best_text
                        total_transplanted += 1

            # Keep noise natural-looking: mild surface corruption only.
            surface_applied = False
            if random.random() < (0.30 + 0.35 * mod_ratio):
                working_text = self._add_spelling_errors(working_text, min(0.45, 0.08 + 0.25 * mod_ratio))
                surface_applied = True
            if random.random() < (0.12 + 0.22 * mod_ratio):
                working_text = self._add_oov_terms(working_text, min(0.22, 0.03 + 0.12 * mod_ratio))
                surface_applied = True
            if mod_ratio >= 0.65 and random.random() < 0.25:
                try:
                    sents = sent_tokenize(working_text)
                    if len(sents) > 1:
                        random.shuffle(sents)
                        working_text = " ".join(sents)
                        surface_applied = True
                except Exception:
                    pass
            if surface_applied:
                total_surface_noised += 1

            if working_text == original_text:
                working_text = self._add_spelling_errors(working_text, min(0.5, 0.12 + 0.35 * mod_ratio))
                if working_text == original_text:
                    working_text = self._add_oov_terms(working_text, min(0.3, 0.08 + 0.2 * mod_ratio))

            modified_texts[idx] = working_text
            total_replaced += replaced_now

        # Save the results
        if save:
            dir_path = self._create_directory('noise', 'text')
            # self._save_numpy(dir_path, f'text_mask_{node_ratio}_{mod_ratio}.npy', text_mask)
            self._save_numpy(dir_path, f'x_text_{node_ratio}_{mod_ratio}.npy', modified_texts)

            avg_replaced = (total_replaced / len(indices)) if len(indices) else 0.0
            self.logger.info(
                f"Generated text noise (graph-aware) with node_ratio={node_ratio}, modify_ratio={mod_ratio}, "
                f"selected_nodes={len(indices)}, avg_replaced_words={avg_replaced:.2f}, "
                f"transplanted_nodes={total_transplanted}, surface_noised_nodes={total_surface_noised}"
            )
        return text_mask, modified_texts

    def generate_structure_noise(self):
        """Generate structure noise by adding random edges."""
        edge_ratio = self.args.edge_ratio

        # Calculate how many edges to add
        add_edge_count = int(self.num_edges * edge_ratio / 2)

        # Create set of existing edges for quick lookup
        existing_edges = set()
        for i in range(self.edge_index.shape[1]):
            src, dst = self.edge_index[0, i], self.edge_index[1, i]
            existing_edges.add((src, dst))
            existing_edges.add((dst, src))  # For undirected graphs

        # Generate random edges that don't already exist
        new_edges = []
        attempts = 0
        max_attempts = add_edge_count * 10  # Limit attempts to avoid infinite loop

        while len(new_edges) < add_edge_count and attempts < max_attempts:
            src = random.randint(0, self.num_nodes - 1)
            dst = random.randint(0, self.num_nodes - 1)

            # Don't add self-loops or duplicate edges
            if src != dst and (src, dst) not in existing_edges and (dst, src) not in existing_edges:
                new_edges.append([src, dst])
                existing_edges.add((src, dst))
                existing_edges.add((dst, src))

            attempts += 1

        # Create new edge index with added edges
        new_edge_arr = np.array(new_edges).T
        if len(new_edges) > 0:
            combined_edge_index = np.concatenate([self.edge_index, new_edge_arr], axis=1)
        else:
            combined_edge_index = self.edge_index

        # Save the results
        dir_path = self._create_directory('noise', 'structure')
        self._save_numpy(dir_path, f'edge_index_{edge_ratio}.npy', combined_edge_index)

        self.logger.info(f"Generated structure noise with edge addition ratio {edge_ratio}, added {len(new_edges)} edges")
        return combined_edge_index

    def generate_label_noise(self):
        """Generate label noise by changing labels to incorrect ones."""
        node_ratio = self.args.node_ratio

        # Create mask to determine which nodes to modify
        label_mask = np.ones(self.num_nodes)
        indices = np.random.choice(self.num_nodes, int(self.num_nodes * node_ratio), replace=False)
        label_mask[indices] = 0

        # Modify labels
        modified_labels = self.labels.copy()
        for idx in indices:
            current_label = modified_labels[idx]
            # Choose a random label different from the current one
            new_label = random.choice([l for l in range(self.num_classes) if l != current_label])
            modified_labels[idx] = new_label

        # Save the results
        dir_path = self._create_directory('noise', 'label')
        # self._save_numpy(dir_path, f'label_mask_{node_ratio}.npy', label_mask)
        self._save_numpy(dir_path, f'y_{node_ratio}.npy', modified_labels)

        self.logger.info(f"Generated label noise with node ratio {node_ratio}")
        return label_mask, modified_labels

    def generate_text_label_noise(self):
        """Generate combined text and label noise."""
        # First generate text noise
        text_mask, modified_texts = self.generate_text_noise()

        # Then generate label noise, but ensure we modify the same nodes
        node_ratio = self.args.node_ratio

        # Create mask based on the same nodes as text noise
        label_mask = text_mask.copy()
        indices = np.where(label_mask == 0)[0]

        # Modify labels for the same nodes
        modified_labels = self.labels.copy()
        for idx in indices:
            current_label = modified_labels[idx]
            # Choose a random label different from the current one
            new_label = random.choice([l for l in range(self.num_classes) if l != current_label])
            modified_labels[idx] = new_label

        # Save combined results
        dir_path = self._create_directory('noise', 'text_label')
        mod_ratio = self.args.modify_ratio

        self._save_numpy(dir_path, f'text_mask_{node_ratio}_{mod_ratio}.npy', text_mask)
        self._save_numpy(dir_path, f'x_text_{node_ratio}_{mod_ratio}.npy', modified_texts)
        self._save_numpy(dir_path, f'label_mask_{node_ratio}_{mod_ratio}.npy', label_mask)
        self._save_numpy(dir_path, f'y_{node_ratio}_{mod_ratio}.npy', modified_labels)

        self.logger.info(f"Generated combined text and label noise")
        return text_mask, modified_texts, label_mask, modified_labels

    def generate(self):
        """Generate all noise datasets."""
        self.logger.info("Generating noise datasets...")

        # Generate structure noise
        self.generate_structure_noise()

        # Generate text noise (text-only artifacts for text_* scenarios)
        self.generate_text_noise(save=True)

        # Generate text + label noise
        self.generate_text_label_noise()

        # Generate label noise
        self.generate_label_noise()

        self.logger.info("Completed noise dataset generation")


class ImbalanceData(BaseUndesirableData):
    """Class for generating datasets with imbalance issues."""

    def generate_text_imbalance(self, save=True):
        """Generate stronger text imbalance with tail-prioritized cross-class transfer."""
        from nltk.tokenize import sent_tokenize

        node_ratio = float(np.clip(self.args.node_ratio, 0.0, 1.0))
        mod_ratio = float(np.clip(self.args.modify_ratio, 0.0, 1.0))

        total_modify = int(self.num_nodes * node_ratio)
        if node_ratio > 0 and total_modify == 0:
            total_modify = 1
        total_modify = min(total_modify, self.num_nodes)

        # Identify tail classes and prioritize them in sampling.
        class_counts = {c: int(np.sum(self.labels == c)) for c in range(self.num_classes)}
        median_count = np.median(list(class_counts.values()))
        tail_classes = [c for c, count in class_counts.items() if count < median_count]
        if not tail_classes:
            sorted_classes = sorted(class_counts.items(), key=lambda x: x[1])
            tail_classes = [c for c, _ in sorted_classes[:max(1, len(sorted_classes) // 2)]]

        tail_mask = np.isin(self.labels, tail_classes)
        tail_indices = np.where(tail_mask)[0]
        head_indices = np.where(~tail_mask)[0]

        tail_target_ratio = float(np.clip(0.7 + 0.2 * mod_ratio, 0.7, 0.9))
        target_tail_num = int(round(total_modify * tail_target_ratio))

        selected_parts = []
        tail_pick = min(target_tail_num, len(tail_indices))
        if tail_pick > 0:
            selected_parts.append(np.random.choice(tail_indices, tail_pick, replace=False))

        remain = total_modify - tail_pick
        head_pick = min(remain, len(head_indices))
        if head_pick > 0:
            selected_parts.append(np.random.choice(head_indices, head_pick, replace=False))

        if selected_parts:
            indices = np.concatenate(selected_parts)
        else:
            indices = np.array([], dtype=np.int64)

        if len(indices) < total_modify:
            remaining_pool = np.setdiff1d(np.arange(self.num_nodes), indices, assume_unique=False)
            extra_pick = min(total_modify - len(indices), len(remaining_pool))
            if extra_pick > 0:
                extra = np.random.choice(remaining_pool, extra_pick, replace=False)
                indices = np.concatenate([indices, extra]) if len(indices) else extra

        if len(indices) > 0:
            np.random.shuffle(indices)
        indices = indices.astype(np.int64)

        text_mask = np.ones(self.num_nodes)
        text_mask[indices] = 0

        # Lazy caches for graph/text statistics used by graph-aware replacement scoring.
        if not hasattr(self, "_imbalance_adj"):
            self._imbalance_adj = [set() for _ in range(self.num_nodes)]
            for src, dst in self.edge_index.T:
                s = int(src)
                d = int(dst)
                if s == d:
                    continue
                self._imbalance_adj[s].add(d)
                self._imbalance_adj[d].add(s)

        token_pattern = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b")

        def _extract_tokens(raw_text):
            txt = self._ensure_str(raw_text).lower()
            return token_pattern.findall(txt)

        if not hasattr(self, "_imbalance_vec"):
            clean_texts = [self._ensure_str(t) for t in self.texts]
            vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=15000)
            mat = vec.fit_transform(clean_texts)
            self._imbalance_vec = vec
            self._imbalance_tfidf = mat
            self._imbalance_feat_names = np.array(vec.get_feature_names_out())

            class_top_tokens = {}
            class_token_rank = {}
            class_indices = {}
            class_sentence_bank = {}
            for c in range(self.num_classes):
                cls_idx = np.where(self.labels == c)[0]
                class_indices[c] = cls_idx.astype(np.int64)
                if len(cls_idx) == 0:
                    class_top_tokens[c] = []
                    class_token_rank[c] = {}
                    class_sentence_bank[c] = []
                    continue

                mean_vec = np.asarray(mat[cls_idx].mean(axis=0)).ravel()
                order = np.argsort(mean_vec)[::-1]
                top_ids = [i for i in order[:300] if mean_vec[i] > 0]
                toks = [self._imbalance_feat_names[i] for i in top_ids]
                class_top_tokens[c] = toks
                token_rank = {}
                denom = max(1, len(toks))
                for rid, tok in enumerate(toks):
                    token_rank[tok] = (denom - rid) / denom
                class_token_rank[c] = token_rank

                # Build per-class sentence pools for cross-class sentence transplantation.
                sentence_pool = []
                sample_size = min(500, len(cls_idx))
                sampled_nodes = np.random.choice(cls_idx, sample_size, replace=False)
                for node_id in sampled_nodes:
                    node_text = clean_texts[int(node_id)].strip()
                    if not node_text:
                        continue
                    try:
                        sents = sent_tokenize(node_text)
                    except Exception:
                        sents = [node_text]
                    for sent in sents:
                        sent = str(sent).strip()
                        wc = len(sent.split())
                        if 6 <= wc <= 70:
                            sentence_pool.append(sent)
                        if len(sentence_pool) >= 1200:
                            break
                    if len(sentence_pool) >= 1200:
                        break
                class_sentence_bank[c] = sentence_pool

            self._imbalance_class_top_tokens = class_top_tokens
            self._imbalance_class_token_rank = class_token_rank
            self._imbalance_node_token_sets = [set(_extract_tokens(t)) for t in clean_texts]
            self._imbalance_class_indices = class_indices
            self._imbalance_class_sentence_bank = class_sentence_bank

            # Optional template snippets from utils/llm prompt descriptions (fallback source only).
            template_bank = {c: [] for c in range(self.num_classes)}
            try:
                from utils.llm.prompt_utils import get_prompt_template  # local optional import
                template_obj = get_prompt_template(self.dataset.name, "classscore")
                template_l = template_obj[0] if isinstance(template_obj, (tuple, list)) and len(template_obj) > 0 else ""
                marker = "###The description of each categroy are:"
                desc_block = template_l.split(marker, 1)[1] if marker in template_l else template_l
                descs = []
                for line in desc_block.splitlines():
                    line = line.strip()
                    if not line or line.startswith("###"):
                        continue
                    m = re.match(r"^([A-Za-z][A-Za-z &'_-]{1,80}):\s*(.+)$", line)
                    if not m:
                        continue
                    desc = m.group(2).strip()
                    if len(desc.split()) >= 4:
                        descs.append(desc)
                if descs:
                    for c in range(self.num_classes):
                        template_bank[c] = [descs[c % len(descs)]]
            except Exception as e:
                self.logger.info(f"text_imbalance template fallback unavailable: {e}")
            self._imbalance_class_template_bank = template_bank

        vec = self._imbalance_vec
        tfidf = self._imbalance_tfidf
        class_top_tokens = self._imbalance_class_top_tokens
        class_token_rank = self._imbalance_class_token_rank
        node_token_sets = self._imbalance_node_token_sets
        class_indices = self._imbalance_class_indices
        class_sentence_bank = self._imbalance_class_sentence_bank
        class_template_bank = getattr(self, "_imbalance_class_template_bank", {c: [] for c in range(self.num_classes)})

        def _replace_once(sentence, src, dst):
            if src == dst:
                return sentence
            return re.sub(rf"\b{re.escape(src)}\b", dst, sentence, count=1, flags=re.IGNORECASE)

        def _mean_similarity(query_vec, nbr_ids):
            if not nbr_ids:
                return 0.0
            scores = query_vec.dot(tfidf[nbr_ids].T)
            vals = np.asarray(scores.todense()).ravel()
            if vals.size == 0:
                return 0.0
            return float(vals.mean())

        def _sample_foreign_chunk(target_class, current_idx):
            parts = []
            donor_text = ""

            sentence_pool = class_sentence_bank.get(target_class, [])
            if sentence_pool:
                sent_num = 1 if mod_ratio < 0.5 else (2 if mod_ratio < 0.8 else 3)
                take = min(sent_num, len(sentence_pool))
                parts.extend(random.sample(sentence_pool, take))

            donor_pool = class_indices.get(target_class, np.array([], dtype=np.int64))
            if len(donor_pool) > 0:
                for _ in range(6):
                    donor_idx = int(donor_pool[np.random.randint(0, len(donor_pool))])
                    if donor_idx == current_idx:
                        continue
                    cand_text = self._ensure_str(self.texts[donor_idx]).strip()
                    if cand_text:
                        donor_text = cand_text
                        break

            template_pool = class_template_bank.get(target_class, [])
            if template_pool and random.random() < (0.25 + 0.55 * mod_ratio):
                parts.append(random.choice(template_pool))

            if not parts and donor_text:
                parts.append(donor_text)

            chunk = " ".join([p.strip() for p in parts if p and str(p).strip()]).strip()
            if chunk:
                max_words = max(14, int(20 + 80 * mod_ratio))
                words = chunk.split()
                if len(words) > max_words:
                    chunk = " ".join(words[:max_words])

            return chunk, donor_text

        modified_texts = self.texts.copy()
        tail_index_set = set(tail_indices.tolist())

        total_replaced_words = 0
        total_truncated = 0
        total_emptied = 0
        total_transplanted = 0
        total_hard_overwrite = 0

        for idx in indices:
            idx = int(idx)
            original_text = self._ensure_str(modified_texts[idx])
            if not original_text.strip():
                continue

            node_label = int(self.labels[idx])
            neighbors = list(self._imbalance_adj[idx])
            same_neighbors = [n for n in neighbors if int(self.labels[n]) == node_label]
            diff_neighbors = [n for n in neighbors if int(self.labels[n]) != node_label]

            # Build pivotal words from class-discriminative + neighborhood-consistent terms.
            toks = _extract_tokens(original_text)
            uniq_toks = list(dict.fromkeys(toks))
            scores = []
            for tok in uniq_toks:
                if len(tok) < 4:
                    continue
                cls_score = class_token_rank.get(node_label, {}).get(tok, 0.0)
                same_cover = 0.0
                if same_neighbors:
                    same_cover = float(np.mean([1.0 if tok in node_token_sets[n] else 0.0 for n in same_neighbors]))
                diff_cover = 0.0
                if diff_neighbors:
                    diff_cover = float(np.mean([1.0 if tok in node_token_sets[n] else 0.0 for n in diff_neighbors]))
                importance = 0.65 * cls_score + 0.35 * (same_cover - diff_cover)
                if importance > 0:
                    scores.append((tok, importance))

            scores.sort(key=lambda x: x[1], reverse=True)
            is_tail = idx in tail_index_set
            pivotal_budget = 2 + int(3 * mod_ratio) + (1 if is_tail else 0)
            pivotal_words = [w for w, _ in scores[:max(1, pivotal_budget)]]

            # Determine a confusing class for cross-class semantic drift.
            if diff_neighbors:
                diff_labels = [int(self.labels[n]) for n in diff_neighbors]
                uniq, cnt = np.unique(diff_labels, return_counts=True)
                confusing_class = int(uniq[int(np.argmax(cnt))])
            else:
                sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
                head_classes = [c for c, _ in sorted_classes[:max(1, len(sorted_classes) // 2)]]
                others = [c for c in head_classes if c != node_label]
                confusing_class = int(random.choice(others)) if others else node_label

            cand_base = class_top_tokens.get(confusing_class, [])[:120]
            if not cand_base:
                cand_base = class_top_tokens.get(node_label, [])[:40]

            working_text = original_text
            node_vec_orig = tfidf[idx]
            orig_same = _mean_similarity(node_vec_orig, same_neighbors)
            orig_diff = _mean_similarity(node_vec_orig, diff_neighbors)

            replaced_words = 0
            for pivot in pivotal_words:
                candidates = []
                if pivot in self.replacements:
                    candidates.append(self.replacements[pivot].lower())
                candidates.extend(cand_base[:40])

                # De-duplicate and filter invalid candidates.
                seen = set()
                clean_candidates = []
                for cand in candidates:
                    c = str(cand).strip().lower()
                    if not c or c == pivot or c in seen or len(c) < 3:
                        continue
                    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", c):
                        continue
                    seen.add(c)
                    clean_candidates.append(c)

                if not clean_candidates:
                    continue

                best_text = None
                best_score = -1e9

                for cand in clean_candidates[:25]:
                    cand_text = _replace_once(working_text, pivot, cand)
                    if cand_text == working_text:
                        continue
                    cand_vec = vec.transform([cand_text])
                    cand_same = _mean_similarity(cand_vec, same_neighbors)
                    cand_diff = _mean_similarity(cand_vec, diff_neighbors)

                    # Graph-aware objective: decrease homophily to same-label neighbors,
                    # increase affinity to different-label neighborhood.
                    graph_drift = (orig_same - cand_same) + 0.9 * (cand_diff - orig_diff)
                    tail_bonus = 0.15 if is_tail else 0.0
                    score = graph_drift + tail_bonus

                    if score > best_score:
                        best_score = score
                        best_text = cand_text

                if best_text is not None and best_text != working_text:
                    working_text = best_text
                    replaced_words += 1

            # Cross-class sentence transplantation (main new perturbation path).
            transplant_prob = min(0.45 + 0.45 * mod_ratio + (0.15 if is_tail else 0.0), 0.98)
            if random.random() < transplant_prob:
                foreign_chunk, donor_text = _sample_foreign_chunk(confusing_class, idx)
                if foreign_chunk:
                    own_keep = max(0.03, 1.0 - (0.60 + 0.35 * mod_ratio + (0.10 if is_tail else 0.0)))
                    own_part = self._truncate_text(working_text, own_keep)

                    candidates = []
                    candidates.append((foreign_chunk, "foreign_only"))
                    candidates.append((f"{foreign_chunk} {own_part}".strip(), "foreign_prefix"))
                    candidates.append((f"{own_part} {foreign_chunk}".strip(), "foreign_suffix"))

                    if donor_text and mod_ratio >= 0.7:
                        donor_keep = max(0.10, 0.45 - 0.20 * mod_ratio)
                        donor_core = self._truncate_text(donor_text, donor_keep)
                        candidates.append((donor_core, "donor_only"))
                        if own_part:
                            candidates.append((f"{donor_core} {own_part}".strip(), "donor_prefix"))

                    cur_vec = vec.transform([working_text])
                    cur_same = _mean_similarity(cur_vec, same_neighbors)
                    cur_diff = _mean_similarity(cur_vec, diff_neighbors)

                    best_text = working_text
                    best_tag = None
                    best_gain = -1e9
                    seen = set()
                    for cand_text, cand_tag in candidates:
                        ctext = str(cand_text).strip()
                        if not ctext or ctext in seen:
                            continue
                        seen.add(ctext)
                        cand_vec = vec.transform([ctext])
                        cand_same = _mean_similarity(cand_vec, same_neighbors)
                        cand_diff = _mean_similarity(cand_vec, diff_neighbors)
                        gain = (cur_same - cand_same) + 0.9 * (cand_diff - cur_diff)
                        gain += 0.10 if is_tail else 0.0
                        if gain > best_gain:
                            best_gain = gain
                            best_text = ctext
                            best_tag = cand_tag

                    # Allow mild negative gain for tail classes to enforce stronger corruption.
                    gain_gate = -0.03 if is_tail else 0.0
                    if best_text != working_text and best_gain > gain_gate:
                        working_text = best_text
                        total_transplanted += 1
                        if best_tag in {"foreign_only", "donor_only"}:
                            total_hard_overwrite += 1

            # Stronger tail-class corruption while retaining readability in most cases.
            if is_tail and random.random() < (0.55 + 0.35 * mod_ratio):
                keep_ratio = max(0.05, (1 - mod_ratio) * 0.45)
                working_text = self._truncate_text(working_text, keep_ratio)
                total_truncated += 1

            if is_tail and mod_ratio >= 0.7 and random.random() < (0.16 + 0.10 * (mod_ratio - 0.7)):
                working_text = ""
                total_emptied += 1

            if working_text == original_text:
                # Last-resort perturbation to guarantee changed samples.
                fallback_keep = max(0.05, (1 - mod_ratio) * (0.35 if is_tail else 0.55))
                working_text = self._truncate_text(original_text, fallback_keep)
                total_truncated += 1

            modified_texts[idx] = working_text
            total_replaced_words += replaced_words

        if save:
            dir_path = self._create_directory('imbalance', 'text')
            self._save_numpy(dir_path, f'x_text_{node_ratio}_{mod_ratio}.npy', modified_texts)

        tail_selected = int(np.isin(indices, tail_indices).sum()) if len(indices) else 0
        head_selected = int(len(indices) - tail_selected)
        actual_tail_ratio = (tail_selected / len(indices)) if len(indices) else 0.0
        avg_replace = (total_replaced_words / len(indices)) if len(indices) else 0.0

        self.logger.info(
            f"Generated text imbalance (IMDGA-lite++) with node_ratio={node_ratio}, modify_ratio={mod_ratio}, "
            f"tail_target_ratio={tail_target_ratio:.2f}, tail_actual_ratio={actual_tail_ratio:.2f}, "
            f"tail_selected={tail_selected}, head_selected={head_selected}, total_selected={len(indices)}, "
            f"avg_replaced_words={avg_replace:.2f}, transplanted_nodes={total_transplanted}, "
            f"hard_overwrite_nodes={total_hard_overwrite}, truncated_nodes={total_truncated}, emptied_nodes={total_emptied}, "
            f"tail_classes={tail_classes}"
        )
        return text_mask, modified_texts

    def generate_structure_imbalance(self):
        """Generate structure imbalance by removing edges from low-degree nodes and adding to high-degree nodes."""
        remove_ratio = self.args.edge_ratio
        add_ratio = self.args.edge_ratio

        # Build graph for analysis
        G = nx.Graph()
        G.add_nodes_from(range(self.num_nodes))
        edges = [(self.edge_index[0, i], self.edge_index[1, i]) for i in range(self.edge_index.shape[1])]
        G.add_edges_from(edges)

        # Calculate node degrees
        degrees = np.array([G.degree(n) for n in range(self.num_nodes)])

        # Select high-degree nodes for adding edges and low-degree nodes for removing
        # high_degree_threshold = np.percentile(degrees, 50)
        # low_degree_threshold = np.percentile(degrees, 50)
        high_degree_threshold = np.percentile(degrees, 40)
        low_degree_threshold = np.percentile(degrees, 80)

        high_degree_nodes = [n for n in range(self.num_nodes) if degrees[n] >= high_degree_threshold]
        low_degree_nodes = [n for n in range(self.num_nodes) if degrees[n] <= low_degree_threshold]

        # Create set of existing edges for quick lookup
        existing_edges = set(edges)
        existing_edges.update([(e[1], e[0]) for e in edges])  # Add reversed edges for undirected graph

        # Remove edges from low-degree nodes
        edges_to_remove = []

        # Get edges connected to low-degree nodes
        low_degree_edges = []
        for n in low_degree_nodes:
            low_degree_edges.extend([(n, nbr) for nbr in G.neighbors(n)])
        
        # num_edges_to_remove = min(len(low_degree_edges), int(len(edges) * remove_ratio))
        num_edges_to_remove = int(len(low_degree_edges)*remove_ratio)

        # Randomly select edges to remove
        if low_degree_edges:
            # edges_to_remove = random.sample(low_degree_edges, min(num_edges_to_remove, len(low_degree_edges)))
            edges_to_remove = random.sample(low_degree_edges,num_edges_to_remove)

        # Add edges to high-degree nodes
        num_edges_to_add = int(len(edges) * add_ratio)
        # num_edges_to_add = num_edges_to_remove
        edges_to_add = []

        # # For each high-degree node, try to connect to other high-degree nodes
        # limit_num = max(1, int(num_edges_to_add / len(high_degree_nodes)))
        # for i, n in enumerate(high_degree_nodes):
        #     if len(edges_to_add) >= num_edges_to_add:
        #         break

        #     # Get other high-degree nodes that n is not connected to
        #     potential_targets = [m for m in high_degree_nodes if m != n and
        #                        (n, m) not in existing_edges and (m, n) not in existing_edges]

        #     # Add edges to some of these nodes
        #     temp_limit_num = min(len(potential_targets), limit_num)
        #     for m in potential_targets[:temp_limit_num]:  # Limit to 3 new connections per node
        #         if len(edges_to_add) >= num_edges_to_add:
        #             break

        #         edges_to_add.append((n, m))
        #         existing_edges.add((n, m))
        #         existing_edges.add((m, n))

        # Update the graph
        print(len(edges_to_remove), len(edges_to_add))
        G.remove_edges_from(edges_to_remove)
        G.add_edges_from(edges_to_add)

        # Create new edge index
        new_edges = list(G.edges())
        new_edge_index = np.array([[e[0], e[1]] for e in new_edges]).T

        # Save the results
        dir_path = self._create_directory('imbalance', 'structure')
        self._save_numpy(dir_path, f'edge_index_{remove_ratio}.npy', new_edge_index)

        self.logger.info(f"Generated structure imbalance with edge remove ratio {remove_ratio}")
        self.logger.info(f"Removed {len(edges_to_remove)} edges")
        return new_edge_index

    def generate_label_imbalance(self):
        """Generate label imbalance by removing nodes from smaller classes."""
        node_ratio = self.args.node_ratio

        # Count nodes per class
        class_counts = {}
        for c in range(self.num_classes):
            class_counts[c] = np.sum(self.labels == c)

        # Find classes with lower counts to make more imbalanced
        median_count = np.median(list(class_counts.values()))
        classes_to_reduce = [c for c, count in class_counts.items() if count < median_count]

        if not classes_to_reduce:
            self.logger.warning("No smaller classes to reduce for label imbalance, using smaller half of classes")
            sorted_classes = sorted(class_counts.items(), key=lambda x: x[1])
            classes_to_reduce = [c for c, _ in sorted_classes[:len(sorted_classes)//2]]

        # Create mask for nodes to keep (1) or remove (0)
        label_mask = np.ones(self.num_nodes)
        removed_nodes = []

        # Remove ratio of nodes from selected classes
        for c in classes_to_reduce:
            class_indices = np.where(self.labels == c)[0]
            num_to_remove = int(len(class_indices) * node_ratio)
            if num_to_remove > 0:
                remove_indices = np.random.choice(class_indices, num_to_remove, replace=False)
                label_mask[remove_indices] = 0
                removed_nodes.extend(remove_indices)

        # Create new labels array with removed nodes
        modified_labels = self.labels.copy()
        # Instead of removing nodes (which would change indices), we'll mark them as -1
        modified_labels[label_mask == 0] = -1

        # Create text mask and modify texts
        text_mask = label_mask.copy()
        modified_texts = self.texts.copy()
        # Set removed texts to empty string
        modified_texts[label_mask == 0] = ""

        # Remove edges connected to removed nodes
        if removed_nodes:
            edge_mask = np.ones(self.edge_index.shape[1], dtype=bool)
            for i in range(self.edge_index.shape[1]):
                src, dst = self.edge_index[0, i], self.edge_index[1, i]
                if src in removed_nodes or dst in removed_nodes:
                    edge_mask[i] = False

            # Create new edge index without removed edges
            new_edge_index = self.edge_index[:, edge_mask]

            # Save the updated edge_index
            dir_path = self._create_directory('imbalance', 'label')
            # self._save_numpy(dir_path, f'edge_index_{node_ratio}.npy', new_edge_index)
            self.logger.info(f"Removed {np.sum(~edge_mask)} edges connected to nodes with removed labels due to imbalance")
        else:
            new_edge_index = self.edge_index

        # Save the results
        dir_path = self._create_directory('imbalance', 'label')
        self._save_numpy(dir_path, f'label_mask_{node_ratio}.npy', label_mask)
        # self._save_numpy(dir_path, f'y_{node_ratio}.npy', modified_labels)
        # self._save_numpy(dir_path, f'text_mask_{node_ratio}.npy', text_mask)
        # self._save_numpy(dir_path, f'x_text_{node_ratio}.npy', modified_texts)

        # Log statistics on class distribution
        old_counts = {c: np.sum(self.labels == c) for c in range(self.num_classes)}
        new_counts = {c: np.sum(modified_labels == c) for c in range(self.num_classes)}
        self.logger.info(f"Generated label imbalance with node removal ratio {node_ratio}")
        self.logger.info(f"Original class counts: {old_counts}")
        self.logger.info(f"New class counts: {new_counts}")

        return label_mask, modified_labels, new_edge_index, text_mask, modified_texts

    def generate(self):
        """Generate all imbalance datasets."""
        self.logger.info("Generating imbalance datasets...")

        # Generate text imbalance
        self.generate_text_imbalance()

        # Generate label imbalance
        self.generate_label_imbalance()

        # Generate structure imbalance
        self.generate_structure_imbalance()

        self.logger.info("Completed imbalance dataset generation")


class UndesirableDataGenerator:
    """Main class for generating all undesirable datasets."""

    def __init__(self, dataset, args, logger, *, prepare_text=True):
        """
        Initialize the data generator.
        
        Args:
            dataset: The dataset object containing graph data
            args: Arguments containing parameters for data generation
            logger: Logger object for logging information
        """
        self.dataset = dataset
        self.args = args
        self.logger = logger

        # Initialize generators
        self.sparsity_gen = SparsityData(dataset, args, logger, prepare_text=prepare_text)
        self.noise_gen = NoiseData(dataset, args, logger, prepare_text=prepare_text)
        self.imbalance_gen = ImbalanceData(dataset, args, logger, prepare_text=prepare_text)

    def generate_all(self):
        """Generate all undesirable datasets."""
        self.logger.info(f"Starting undesirable dataset generation for {self.dataset.name} dataset")

        # Generate all types of datasets
        self.sparsity_gen.generate()
        self.noise_gen.generate()
        self.imbalance_gen.generate()

        self.logger.info(f"Completed all undesirable dataset generation for {self.dataset.name} dataset")
