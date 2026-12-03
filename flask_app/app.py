# flask_app/app.py
# Backend of the Chrome plugin. Loads the model registered by the DVC pipeline (register_model.py) from MLflow.

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend before importing pyplot

import io
import os
import re
import json
import pickle

import emoji
import contractions
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import mlflow
import mlflow.sklearn
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from mlflow.tracking import MlflowClient
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# ----------------------------------------------------------------------------------------------
# Settings (same server and model name as src/model/register_model.py)
# ----------------------------------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://ec2-13-60-12-160.eu-north-1.compute.amazonaws.com:5000/')
MODEL_NAME = 'yt_chrome_plugin_model'
MODEL_ALIAS = 'staging'          # change to e.g. 'production' once you promote a version

# Used only if the vectorizer / label map cannot be downloaded from the MLflow run
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
LOCAL_VECTORIZER_PATH = os.path.join(ROOT_DIR, 'models', 'vectorizer.pkl')
LOCAL_LABEL_MAP_PATH = os.path.join(ROOT_DIR, 'models', 'label_map.json')

# The plugin works with -1 / 0 / 1, the model with the labels from params.yaml (negative = 2)
NAME_TO_SENTIMENT = {'negative': -1, 'neutral': 0, 'positive': 1}


# ----------------------------------------------------------------------------------------------
# Preprocessing: this MUST be identical to src/data/data_preprocessing.py, because the model was
# trained on text cleaned this way. If you change one, change the other.
# ----------------------------------------------------------------------------------------------
for package in ('stopwords', 'wordnet', 'averaged_perceptron_tagger_eng'):
    nltk.download(package, quiet=True)

KEEP_WORDS = {'not', 'no', 'nor', 'never', 'but', 'however', 'yet', 'very', 'too', 'against'}
STOP_WORDS = set(stopwords.words('english')) - KEEP_WORDS
LEMMATIZER = WordNetLemmatizer()

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"(@\w+|\bu/\w+|\br/\w+)")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
REPEAT_RE = re.compile(r"(.)\1{2,}")
NON_TEXT_RE = re.compile(r"[^a-z0-9\s!?.,]")
PUNCT_REPEAT_RE = re.compile(r"([!?.,])\1+")
PUNCT_SPLIT_RE = re.compile(r"([!?.,])")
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
        print(f"Error in preprocessing comment: {e}")
        return comment


# ----------------------------------------------------------------------------------------------
# Load the model, the vectorizer and the label map
# ----------------------------------------------------------------------------------------------
def load_model_and_vectorizer():
    """Load the registered model from MLflow. The vectorizer and label map are taken from the same
    MLflow run as the model, so they always match it (local files are the fallback)."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.sklearn.load_model(model_uri)
    version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    print(f"Loaded {MODEL_NAME} version {version.version} (alias '{MODEL_ALIAS}')")

    try:
        vectorizer_path = mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path='vectorizer/vectorizer.pkl')
        label_map_path = mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path='label_map.json')
    except Exception as e:
        print(f"Could not download the vectorizer / label map from MLflow ({e}). Using the local files in models/.")
        vectorizer_path, label_map_path = LOCAL_VECTORIZER_PATH, LOCAL_LABEL_MAP_PATH

    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)

    with open(label_map_path) as f:
        class_names = json.load(f)['class_names']          # e.g. {"2": "negative", "0": "neutral", "1": "positive"}
    label_to_sentiment = {int(label): NAME_TO_SENTIMENT[name] for label, name in class_names.items()}

    return model, vectorizer, label_to_sentiment


model, vectorizer, MODEL_LABEL_TO_SENTIMENT = load_model_and_vectorizer()


def predict_sentiments(comments):
    """Preprocess, vectorize and predict. Returns the sentiments as strings: '1', '0' or '-1'."""
    preprocessed_comments = [preprocess_comment(comment) for comment in comments]
    features = vectorizer.transform(preprocessed_comments)
    predictions = model.predict(features)
    return [str(MODEL_LABEL_TO_SENTIMENT[int(pred)]) for pred in predictions]


# ----------------------------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------------------------
@app.route('/predict_with_timestamps', methods=['POST'])
def predict_with_timestamps():
    data = request.json
    comments_data = data.get('comments')

    if not comments_data:
        return jsonify({"error": "No comments provided"}), 400

    try:
        comments = [item['text'] for item in comments_data]
        timestamps = [item['timestamp'] for item in comments_data]
        predictions = predict_sentiments(comments)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    # Return the original comments, predicted sentiments and timestamps
    response = [{"comment": comment, "sentiment": sentiment, "timestamp": timestamp}
                for comment, sentiment, timestamp in zip(comments, predictions, timestamps)]
    return jsonify(response)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    comments = data.get('comments')

    if not comments:
        return jsonify({"error": "No comments provided"}), 400

    try:
        predictions = predict_sentiments(comments)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    response = [{"comment": comment, "sentiment": sentiment} for comment, sentiment in zip(comments, predictions)]
    return jsonify(response)


@app.route('/generate_chart', methods=['POST'])
def generate_chart():
    try:
        data = request.get_json()
        sentiment_counts = data.get('sentiment_counts')

        if not sentiment_counts:
            return jsonify({"error": "No sentiment counts provided"}), 400

        # Prepare data for the pie chart (categories with 0 comments are left out)
        slices = [
            ('Positive', int(sentiment_counts.get('1', 0)), '#36A2EB'),    # Blue
            ('Neutral', int(sentiment_counts.get('0', 0)), '#C9CBCF'),     # Gray
            ('Negative', int(sentiment_counts.get('-1', 0)), '#FF6384'),   # Red
        ]
        slices = [s for s in slices if s[1] > 0]
        if not slices:
            raise ValueError("Sentiment counts sum to zero")
        labels, sizes, colors = zip(*slices)

        # Generate the pie chart
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140, textprops={'color': 'w'})
        ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.

        # Save the chart to a BytesIO object
        img_io = io.BytesIO()
        fig.savefig(img_io, format='PNG', transparent=True)
        img_io.seek(0)
        plt.close(fig)

        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_chart: {e}")
        return jsonify({"error": f"Chart generation failed: {str(e)}"}), 500


@app.route('/generate_wordcloud', methods=['POST'])
def generate_wordcloud():
    try:
        data = request.get_json()
        comments = data.get('comments')

        if not comments:
            return jsonify({"error": "No comments provided"}), 400

        # Preprocess comments and combine them into a single string
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]
        text = ' '.join(preprocessed_comments)
        if not text.strip():
            return jsonify({"error": "No words left in the comments after preprocessing"}), 400

        # Generate the word cloud ('timestamp' is a marker added by the preprocessing, not a real word)
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='black',
            colormap='Blues',
            stopwords=set(stopwords.words('english')) | {'timestamp'},
            collocations=False
        ).generate(text)

        # Save the word cloud to a BytesIO object
        img_io = io.BytesIO()
        wordcloud.to_image().save(img_io, format='PNG')
        img_io.seek(0)

        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_wordcloud: {e}")
        return jsonify({"error": f"Word cloud generation failed: {str(e)}"}), 500


@app.route('/generate_trend_graph', methods=['POST'])
def generate_trend_graph():
    try:
        data = request.get_json()
        sentiment_data = data.get('sentiment_data')

        if not sentiment_data:
            return jsonify({"error": "No sentiment data provided"}), 400

        # Convert sentiment_data to DataFrame (timestamps come as UTC ISO strings, e.g. 2024-05-01T10:00:00Z)
        df = pd.DataFrame(sentiment_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True).dt.tz_localize(None)
        df['sentiment'] = df['sentiment'].astype(int)
        df.set_index('timestamp', inplace=True)

        sentiment_labels = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
        colors = {-1: 'red', 0: 'gray', 1: 'green'}

        # Count the sentiments per month ('MS' = month start) and turn the counts into percentages
        monthly_counts = df.resample('MS')['sentiment'].value_counts().unstack(fill_value=0)
        monthly_totals = monthly_counts.sum(axis=1)
        monthly_percentages = (monthly_counts.T / monthly_totals).T * 100

        # Make sure all three sentiment columns exist, in the order -1, 0, 1
        for sentiment_value in [-1, 0, 1]:
            if sentiment_value not in monthly_percentages.columns:
                monthly_percentages[sentiment_value] = 0
        monthly_percentages = monthly_percentages[[-1, 0, 1]]

        # Plotting
        fig, ax = plt.subplots(figsize=(12, 6))
        for sentiment_value in [-1, 0, 1]:
            ax.plot(monthly_percentages.index, monthly_percentages[sentiment_value],
                    marker='o', linestyle='-', label=sentiment_labels[sentiment_value], color=colors[sentiment_value])

        ax.set_title('Monthly Sentiment Percentage Over Time')
        ax.set_xlabel('Month')
        ax.set_ylabel('Percentage of Comments (%)')
        ax.grid(True)
        ax.tick_params(axis='x', rotation=45)

        # Format the x-axis dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=12))

        ax.legend()
        fig.tight_layout()

        # Save the trend graph to a BytesIO object
        img_io = io.BytesIO()
        fig.savefig(img_io, format='PNG')
        img_io.seek(0)
        plt.close(fig)

        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_trend_graph: {e}")
        return jsonify({"error": f"Trend graph generation failed: {str(e)}"}), 500


if __name__ == '__main__':
    # debug=False: debug mode starts the app twice, which would load the model twice
    app.run(host='0.0.0.0', port=5000, debug=False)
