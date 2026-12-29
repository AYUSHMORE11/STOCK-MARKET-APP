# 📈 ChartLine – AI-Powered Stock Market Intelligence Platform

ChartLine is an AI-powered stock market intelligence platform developed using Python and Streamlit. It integrates Machine Learning, Deep Learning, Natural Language Processing (NLP), Generative AI and financial data analysis into a single application.

The platform provides tools for stock analysis, market monitoring, price forecasting, candlestick pattern recognition, trading signals and AI-powered financial insights.

---

## 🏗️ System Architecture

The following diagram illustrates the overall architecture of ChartLine, including its application modules and external services.

![ChartLine System Architecture](assets/architecture.png)

---

## 🚀 Key Features

### 📊 1. Market Intelligence
- Interactive stock market dashboard.
- Historical stock price analysis.
- Market news feed.
- Personal stock watchlist.
- Technical analysis and market insights.

### 💰 2. Trading Signals
- NIFTY 50 stock scanner.
- RSI-based stock screening.
- Moving average analysis.
- Trading plan generation.
- Stop-loss and target price calculator.

### 🤖 3. AI Stock Chat
- AI-powered stock market chatbot.
- Stock-related conversations.
- Market data integration.
- AI-generated stock analysis and responses.

### 🧠 4. Machine Learning – Stock Forecasting
- Next-day stock price prediction.
- Implementation of five ML algorithms:
  - Linear Regression
  - Random Forest
  - Gradient Boosting
  - Decision Tree
  - K-Nearest Neighbors (KNN)
- Model prediction and performance comparison.

### 📉 5. Deep Learning – CNN Pattern Recognition
- CNN-based candlestick pattern recognition.
- Image-based pattern classification.
- Recognition of 15 candlestick patterns and a No Pattern class.
- Bullish and bearish pattern identification.

### 📰 6. News & Sentiment Analysis
- Stock market news collection.
- NLP-based sentiment analysis.
- Positive, negative and neutral sentiment classification.
- Financial news insights.

### 📄 7. Financial Report Analysis – RAG
- PDF-based financial report analysis.
- Retrieval-Augmented Generation (RAG).
- Ask questions about uploaded financial documents.
- Retrieves relevant document information to generate answers.

### ⭐ 8. Watchlist
- Track selected stocks.
- Monitor stock market information.
- Access stock-related insights.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Application Framework | Streamlit |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras, CNN |
| Generative AI | Groq API, LLM |
| NLP | FinBERT, VADER |
| RAG | LangChain, ChromaDB |
| Stock Market Data | Yahoo Finance (yfinance) |
| News Data | Finnhub, RSS |
| Development Tools | VS Code, Git, GitHub |

---

## 📂 Project Structure

```text
STOCK-MARKET-APP/
│
├── AIANALYSIS/
├── CHAT/
├── DASHBOARD/
├── MLMODEL/
├── MONEY/
├── NEWS/
├── PATTERN/
├── RAG/
├── WATCHLIST/
│
├── assets/
│   ├── HTML files
│   ├── CSS files
│   └── architecture.png
│
├── APP.py
├── logo2.png
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AYUSHMORE11/STOCK-MARKET-APP.git
```

### 2. Navigate to the Project Directory

```bash
cd STOCK-MARKET-APP
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

For Windows PowerShell:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure API Keys

Create a `.env` file in the project root and configure the API credentials required by the application.

Keep your API keys private. Never upload your `.env` file to GitHub.

### 7. Run the Application

```bash
streamlit run APP.py
```

---

## 🎯 Project Objective

The main objective of ChartLine is to integrate traditional stock market analysis with modern Artificial Intelligence technologies.

The project explores practical applications of:

- Machine Learning for stock price forecasting.
- Deep Learning for candlestick pattern recognition.
- NLP for financial news sentiment analysis.
- Generative AI for intelligent stock conversations.
- RAG for financial document understanding.
- Technical indicators for identifying potential trading opportunities.

---

## ⚠️ Disclaimer

ChartLine is developed for educational and research purposes.

Stock predictions, trading signals and AI-generated insights are not guaranteed to be accurate. Market conditions can change, and users should conduct their own research before making investment decisions.

ChartLine does not guarantee investment returns or provide personalised financial advice.

---

## 👨‍💻 Developer

**Ayush More**

- GitHub: [@AYUSHMORE11](https://github.com/AYUSHMORE11)
- LinkedIn: [Ayush More](https://www.linkedin.com/in/ayush-more-a886333a2/)

---

⭐ If you find ChartLine interesting, consider giving this repository a star!

**Built with Python, Machine Learning and Artificial Intelligence.**
