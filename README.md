
# Data-Driven Stock Market Analysis & Visualization Dashboard

A dynamic, end-to-end stock market data analysis and visualization dashboard built entirely in Python. This project processes historical market data, analyzes sector trends, evaluates stock volatility, and generates comprehensive visual insights to help users make data-driven investment decisions.

## 📊 Visualizations Generated

The pipeline automatically processes raw sector and stock data to generate the following analytical plots (saved directly in the repository):

* **`avg_yearly_return.png`**: Compares the average annual returns across different stocks or sectors to identify long-term growth drivers.
* **`correlation_price_heatmap.png`**: A statistical heatmap showcasing price correlations between various assets to help optimize portfolio diversification.
* **`top_10_companies_volatility_plot.png`**: Highlights market risk by tracking and ranking the top 10 most volatile companies based on price fluctuations.
* **`top_5_gainer_&_loser_(month_wise).png`**: A month-by-month breakdown tracking the top 5 market gainers and top 5 losers to spot cyclical trends.

---

## 🛠️ Tech Stack & Architecture

* **Language:** Python 3.x
* **Environment:** Jupyter Notebook (`.ipynb`) for interactive data exploration and prototyping.
* **Core Libraries:** * `pandas` & `numpy` for data cleaning, aggregation, and financial metrics calculation.
* `matplotlib` & `seaborn` for generating high-quality statistical data visualizations.



---

## 📂 Project Structure

```text
├── Project 2/                      # Core analysis scripts and notebooks
├── Sector_data - Sheet1.csv        # Raw dataset containing sector and company stock details
├── avg_yearly_return.png           # Output: Annual return trends
├── correlation_price_heatmap.png   # Output: Asset correlation matrix
├── top_10_companies_volatility.png # Output: Risk and volatility tracking
└── top_5_gainer & loser...png       # Output: Monthly performance leaders

```

---

## 🚀 Getting Started

### 1. Prerequisites

Ensure you have Python installed, then install the required dependencies:

```bash
pip install pandas numpy matplotlib seaborn jupyter

```

### 2. Running the Analysis

1. Clone this repository to your local machine.
2. Open the project notebook:
```bash
jupyter notebook

```


3. Run the core notebooks inside the `Project 2/` directory to process the `Sector_data - Sheet1.csv` file and regenerate the visualization plots.

---

## 📈 Future Roadmap

* Integrate live financial data fetching via APIs (e.g., `yfinance`).
* Migrate the static plots into an interactive web application dashboard using **Streamlit** or **Plotly Dash**.
* Add predictive modeling features using machine learning to forecast basic stock trends.
