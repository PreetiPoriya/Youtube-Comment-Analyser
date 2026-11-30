# src/data/data_preprocessing.py

import pandas as pd
import os
import re
import sys
import logging
import nltk
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# logging configuration
logger = logging.getLogger('data_preprocessing')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('preprocessing_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


# Download required NLTK data
for package in ('stopwords', 'wordnet', 'averaged_perceptron_tagger_eng'):
    nltk.download(package, quiet=True)

# Stopwords that change the sentiment of a comment are KEPT
KEEP_WORDS = {'not', 'no', 'nor', 'never', 'but', 'however', 'yet', 'very', 'too', 'against'}
STOP_WORDS = set(stopwords.words('english')) - KEEP_WORDS
LEMMATIZER = WordNetLemmatizer()

# Patterns
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"(@\w+|\bu/\w+|\br/\w+)")            # @user, u/user, r/sub
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")    # 3:45, 1:02:10
REPEAT_RE = re.compile(r"(.)\1{2,}")                           # sooooo -> soo
NON_TEXT_RE = re.compile(r"[^a-z0-9\s!?.,]")                   # keep letters, digits and ! ? . ,
PUNCT_REPEAT_RE = re.compile(r"([!?.,])\1+")                   # !!! -> !
PUNCT_SPLIT_RE = re.compile(r"([!?.,])")                       # make punctuation its own token
SPACES_RE = re.compile(r"\s+")


def _wordnet_pos(tag: str) -> str:
    """Map an NLTK POS tag to the WordNet POS the lemmatizer expects."""
    if tag.startswith('J'):
        return 'a'   # adjective
    if tag.startswith('V'):
        return 'v'   # verb
    if tag.startswith('R'):
        return 'r'   # adverb
    return 'n'       # noun (default)


# Define the preprocessing function (same cleaning that produced cleaned_data.csv in the experiments)
def preprocess_comment(comment):
    """Apply preprocessing transformations to a comment."""
    try:
        if not isinstance(comment, str):
            return ''

        # Emojis -> words, before anything is stripped
        comment = emoji.demojize(comment, delimiters=(' ', ' ')).replace('_', ' ')

        # Remove URLs and mentions, mark timestamps
        comment = URL_RE.sub(' ', comment)
        comment = MENTION_RE.sub(' ', comment)
        comment = TIMESTAMP_RE.sub(' timestamp ', comment)

        # Reddit leftovers
        comment = comment.replace('[deleted]', ' ').replace('[removed]', ' ')

        # Convert to lowercase and expand contractions ("don't" -> "do not")
        comment = comment.lower()
        comment = contractions.fix(comment)

        # Newlines, repeated letters, unwanted characters, extra spaces
        comment = comment.replace('\n', ' ')
        comment = REPEAT_RE.sub(r'\1\1', comment)
        comment = NON_TEXT_RE.sub(' ', comment)
        comment = PUNCT_REPEAT_RE.sub(r'\1', comment)
        comment = PUNCT_SPLIT_RE.sub(r' \1 ', comment)
        comment = SPACES_RE.sub(' ', comment).strip()

        # Remove stopwords but retain important ones for sentiment analysis
        words = [word for word in comment.split() if word not in STOP_WORDS]
        if not words:
            return ''

        # Lemmatize the words using their part of speech
        tagged = nltk.pos_tag(words)
        return ' '.join(LEMMATIZER.lemmatize(word, _wordnet_pos(tag)) for word, tag in tagged)
    except Exception as e:
        logger.error(f"Error in preprocessing comment: {e}")
        return comment


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Apply preprocessing to the text data in the dataframe."""
    try:
        df = df.copy()
        df['clean_comment'] = df['clean_comment'].fillna('').apply(preprocess_comment)
        logger.debug('Text normalization completed')
        return df
    except Exception as e:
        logger.error(f"Error during text normalization: {e}")
        raise


def clean_after_normalization(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple:
    """Cleaning can empty a comment or make different comments identical.
    Remove empty comments and duplicates, and remove test comments that also appear in the training data
    (otherwise the test score would be optimistic)."""
    try:
        train_df = train_df[train_df['clean_comment'].str.strip() != ''].drop_duplicates()
        test_df = test_df[test_df['clean_comment'].str.strip() != ''].drop_duplicates()

        seen_in_train = test_df['clean_comment'].isin(set(train_df['clean_comment']))
        test_df = test_df[~seen_in_train]

        logger.debug('After cleaning: train=%d rows, test=%d rows (%d test rows also in train were dropped)',
                     len(train_df), len(test_df), int(seen_in_train.sum()))
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
    except Exception as e:
        logger.error(f"Error while cleaning the processed data: {e}")
        raise


def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    """Save the processed train and test datasets."""
    try:
        interim_data_path = os.path.join(data_path, 'interim')
        logger.debug(f"Creating directory {interim_data_path}")

        os.makedirs(interim_data_path, exist_ok=True)  # Ensure the directory is created
        logger.debug(f"Directory {interim_data_path} created or already exists")

        train_data.to_csv(os.path.join(interim_data_path, "train_processed.csv"), index=False)
        test_data.to_csv(os.path.join(interim_data_path, "test_processed.csv"), index=False)

        logger.debug(f"Processed data saved to {interim_data_path}")
    except Exception as e:
        logger.error(f"Error occurred while saving data: {e}")
        raise


def get_root_directory() -> str:
    """Get the root directory (two levels up from this script's location)."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, '../../'))


def main():
    try:
        logger.debug("Starting data preprocessing...")
        root_dir = get_root_directory()

        # Fetch the data from data/raw
        train_data = pd.read_csv(os.path.join(root_dir, 'data/raw/train.csv'))
        test_data = pd.read_csv(os.path.join(root_dir, 'data/raw/test.csv'))
        logger.debug('Data loaded successfully')

        # Preprocess the data
        train_processed_data = normalize_text(train_data)
        test_processed_data = normalize_text(test_data)

        # Remove empty rows and duplicates created by the cleaning
        train_processed_data, test_processed_data = clean_after_normalization(train_processed_data, test_processed_data)

        # Save the processed data
        save_data(train_processed_data, test_processed_data, data_path=os.path.join(root_dir, 'data'))
    except Exception as e:
        logger.error('Failed to complete the data preprocessing process: %s', e)
        print(f"Error: {e}")
        sys.exit(1)          # a non-zero exit code tells DVC that the stage failed


if __name__ == '__main__':
    main()
