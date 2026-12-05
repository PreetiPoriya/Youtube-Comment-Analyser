# FROM python:3.10-slim

# WORKDIR /app

# RUN apt-get update && apt-get install -y libgomp1

# COPY flask_app/ /app/

# COPY tfidf_vectorizer.pkl /app/tfidf_vectorizer.pkl

# RUN pip install -r requirements.txt

# RUN python -m nltk.downloader stopwords wordnet

# EXPOSE 5000

# CMD ["python", "app.py"]

FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY flask_app/requirements.txt .

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install -r requirements.txt \
    && python -m nltk.downloader -d /usr/local/share/nltk_data \
       stopwords wordnet averaged_perceptron_tagger averaged_perceptron_tagger_eng

# The model and vectorizer are NOT in the image: app.py loads them from MLflow at startup
COPY flask_app/ .

EXPOSE 5000

CMD ["python", "app.py"]