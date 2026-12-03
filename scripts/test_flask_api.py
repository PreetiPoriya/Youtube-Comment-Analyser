# tests/test_flask_app.py
# Tests for the Flask backend (flask_app/app.py).
# The Flask app must be running first:  python flask_app/app.py
# Then run the tests:                   pytest tests/test_flask_app.py -v

import os
import pytest
import requests

BASE_URL = os.getenv("API_URL", "http://localhost:5000")   # set API_URL to test a deployed server
TIMEOUT = 60                                                # seconds (the first prediction can be slow)
VALID_SENTIMENTS = {"1", "0", "-1"}                         # the backend returns the sentiment as a string


@pytest.fixture(scope="session", autouse=True)
def server_is_running():
    """Stop with a clear message if the Flask server is not reachable."""
    try:
        requests.get(BASE_URL, timeout=5)
    except requests.exceptions.ConnectionError:
        pytest.fail(f"Flask server is not reachable at {BASE_URL}. Start it with: python flask_app/app.py")


# ----------------------------------------------------------------------------------------------
# /predict
# ----------------------------------------------------------------------------------------------
def test_predict_endpoint():
    comments = ["This is a great product!", "Not worth the money.", "It's okay."]
    response = requests.post(f"{BASE_URL}/predict", json={"comments": comments}, timeout=TIMEOUT)

    assert response.status_code == 200
    result = response.json()
    assert isinstance(result, list)
    assert len(result) == len(comments)
    assert [item["comment"] for item in result] == comments           # comments come back in the same order
    assert all(item["sentiment"] in VALID_SENTIMENTS for item in result)


def test_predict_obvious_sentiments():
    """Sanity check of the model itself: clearly positive and clearly negative comments."""
    comments = ["I love this video, it is amazing and so helpful!", "This is terrible, I hate it."]
    response = requests.post(f"{BASE_URL}/predict", json={"comments": comments}, timeout=TIMEOUT)

    assert response.status_code == 200
    positive, negative = response.json()
    assert positive["sentiment"] == "1"
    assert negative["sentiment"] == "-1"


def test_predict_without_comments_returns_400():
    response = requests.post(f"{BASE_URL}/predict", json={}, timeout=TIMEOUT)
    assert response.status_code == 400
    assert "error" in response.json()


# ----------------------------------------------------------------------------------------------
# /predict_with_timestamps
# ----------------------------------------------------------------------------------------------
def test_predict_with_timestamps_endpoint():
    data = {
        "comments": [
            {"text": "This is fantastic!", "timestamp": "2024-10-25T10:00:00Z"},
            {"text": "Could be better.", "timestamp": "2024-10-26T14:00:00Z"}
        ]
    }
    response = requests.post(f"{BASE_URL}/predict_with_timestamps", json=data, timeout=TIMEOUT)

    assert response.status_code == 200
    result = response.json()
    assert len(result) == 2
    assert all(item["sentiment"] in VALID_SENTIMENTS for item in result)
    assert [item["timestamp"] for item in result] == ["2024-10-25T10:00:00Z", "2024-10-26T14:00:00Z"]
    assert all("comment" in item for item in result)


def test_predict_with_timestamps_without_comments_returns_400():
    response = requests.post(f"{BASE_URL}/predict_with_timestamps", json={}, timeout=TIMEOUT)
    assert response.status_code == 400
    assert "error" in response.json()


# ----------------------------------------------------------------------------------------------
# Charts and images
# ----------------------------------------------------------------------------------------------
def test_generate_chart_endpoint():
    data = {"sentiment_counts": {"1": 5, "0": 3, "-1": 2}}
    response = requests.post(f"{BASE_URL}/generate_chart", json=data, timeout=TIMEOUT)

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "image/png"


def test_generate_chart_with_a_missing_category():
    """The plugin sends 0 for categories without comments; the pie chart must still work."""
    data = {"sentiment_counts": {"1": 7, "0": 0, "-1": 0}}
    response = requests.post(f"{BASE_URL}/generate_chart", json=data, timeout=TIMEOUT)

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "image/png"


def test_generate_chart_without_counts_returns_400():
    response = requests.post(f"{BASE_URL}/generate_chart", json={}, timeout=TIMEOUT)
    assert response.status_code == 400


def test_generate_wordcloud_endpoint():
    data = {"comments": ["Love this!", "Not so great.", "Absolutely amazing!", "Horrible experience."]}
    response = requests.post(f"{BASE_URL}/generate_wordcloud", json=data, timeout=TIMEOUT)

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "image/png"


def test_generate_wordcloud_without_comments_returns_400():
    response = requests.post(f"{BASE_URL}/generate_wordcloud", json={}, timeout=TIMEOUT)
    assert response.status_code == 400


def test_generate_trend_graph_endpoint():
    """The plugin sends the YouTube timestamps (ISO format, UTC) and the sentiment as a number."""
    data = {
        "sentiment_data": [
            {"timestamp": "2024-09-01T10:00:00Z", "sentiment": 1},
            {"timestamp": "2024-10-02T11:30:00Z", "sentiment": 0},
            {"timestamp": "2024-11-03T09:15:00Z", "sentiment": -1}
        ]
    }
    response = requests.post(f"{BASE_URL}/generate_trend_graph", json=data, timeout=TIMEOUT)

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "image/png"


def test_generate_trend_graph_without_data_returns_400():
    response = requests.post(f"{BASE_URL}/generate_trend_graph", json={}, timeout=TIMEOUT)
    assert response.status_code == 400
