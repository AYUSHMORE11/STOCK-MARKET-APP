# Financial news sentiment in the terminal: FinBERT + VADER

import os

import nltk
import requests
from dotenv import load_dotenv
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import pipeline

load_dotenv()
API_KEY = os.getenv("FINNHUB_API_KEY")


def get_news():
    response = requests.get(
        "https://finnhub.io/api/v1/news",
        params={"category": "general", "token": API_KEY},
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def vader_label(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def main():
    if not API_KEY:
        raise SystemExit("FINNHUB_API_KEY not found in .env")

    try:
        news = get_news()
    except requests.RequestException as e:
        # the error text can contain the API key, so print only its type
        raise SystemExit(f"Could not fetch news ({type(e).__name__}).")

    headlines = [n["headline"].strip() for n in news if (n.get("headline") or "").strip()][:10]
    if not headlines:
        raise SystemExit("No news available.")

    print("Loading models...")
    nltk.download("vader_lexicon", quiet=True)
    vader = SentimentIntensityAnalyzer()
    finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")

    print("\n===== FINANCIAL NEWS SENTIMENT =====")
    for number, headline in enumerate(headlines, start=1):
        result = finbert(headline, truncation=True)[0]
        score = vader.polarity_scores(headline)["compound"]

        print(f"\n{number}. {headline}")
        print(f"   FinBERT : {result['label'].capitalize()} ({result['score']:.3f})")
        print(f"   VADER   : {vader_label(score)} ({score:+.3f})")


if __name__ == "__main__":
    main()