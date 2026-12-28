<div align="center">

# 📈 AlphaEdge: AI-Powered Multi-Market Portfolio Manager

**A quantitative portfolio system with a fully automated daily MLOps pipeline**

Machine-learning driven stock selection and portfolio allocation, deployed on the CAC40 with an architecture designed to extend to other markets.

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cac40-smart-portfolio-asset.streamlit.app/)
[![MLflow Registry](https://img.shields.io/badge/MLflow-Model%20Registry-0194E2.svg)](https://soradata-alphaedge-registry.hf.space)
[![GitHub release (latest by date)](https://img.shields.io/github/v/release/SORADATA/Alphaedge-quant-analytics?color=orange&label=version)](https://github.com/SORADATA/Alphaedge-quant-analytics/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

[🌐 **Live Dashboard**](https://cac40-smart-portfolio-asset.streamlit.app/) •
[📊 **Performance**](#-performance) •
[🏗️ **Architecture**](#️-architecture) •
[🚀 **Quick Start**](#-quick-start) •
[🐛 **Issues**](https://github.com/SORADATA/Alphaedge-quant-analytics/issues)

</div>

---

## 🎯 Overview

AlphaEdge is an end-to-end, automated portfolio pipeline: it refreshes market data every weekday, scores the stocks of an index, builds a risk-controlled portfolio and publishes the results to a dashboard.

> **Key finding:** once a data leakage bug was fixed, the model showed **no predictive power** on the CAC40 (out-of-sample AUC 0.502). The value of this project is the pipeline and the evaluation method, not the signals. See [Performance](#-performance).

It combines in a single codebase:

- **Feature engineering** on daily price data (momentum, risk, liquidity, technical indicators)
- **An ensemble classifier** (XGBoost + LightGBM + Ridge, stacked) that outputs an upside probability per stock
- **Portfolio optimization** (Black-Litterman + CVaR minimization)
- **A daily automated pipeline** (GitHub Actions) that refreshes data, signals and the dashboard
- **A model registry and promotion workflow** (MLflow) so that a new model only goes live if it beats the current champion

The production setup targets the **CAC40**. Market-specific settings live in `config/markets/`, so other universes can be added without touching the core code.

---

## 🌟 Core Features

### 🧠 Machine Learning
- Stacked ensemble: **XGBoost + LightGBM + calibrated Ridge**, combined by a **Logistic Regression** meta-model
- Hyperparameter search with **Optuna**, validated with **purged cross-validation and embargo** to avoid temporal leakage
- **Walk-forward evaluation** and a **shadow test** against the current champion before any promotion

### ⚖️ Portfolio Construction
- **Black-Litterman**, with views derived from the model's upside probabilities
- **EfficientCVaR (95%)** to control tail risk, with weight bounds
- **Ledoit-Wolf** covariance shrinkage for stable estimates
- Monthly rebalancing with turnover, transaction costs and management fees; equal-weight fallback if the optimizer fails

### ☁️ MLOps
- Daily scheduled run (Mon-Fri) via GitHub Actions, plus manual trigger
- **MLflow** registry with a `champion` alias; artifacts stored on Hugging Face
- Local model fallback (`ensemble_model.pkl` + `model_card.json`) if the remote registry is unavailable
- Hugging Face Dataset used as the single source of truth for the dashboard

### 📊 Visualization
- Streamlit dashboard: KPIs, strategy vs benchmark, drawdown, allocation, daily signals, model details, rebalance history

---

## 📸 Dashboard Preview

<div align="center">

| Portfolio Performance | AI Trading Signals |
|:---:|:---:|
| ![Dashboard Overview](docs/images/Dashboard.png) | ![Trading Signals](docs/images/Signal.png) |

</div>

---

## 📊 Performance

> ⚠️ Simulated results, **not live trading**. Past performance does not guarantee future results.

Rolling backtest on the CAC40 over about 4 years (to December 2026). The model is retrained every 6 months and only sees data available at each date.

| Metric | Strategy | Equal weight | CAC40 (`^FCHI`) |
|---|:---:|:---:|:---:|
| Total return | 59.1% | 34.6% | 27.4% |
| Sharpe ratio | 0.81 | 0.57 | 0.49 |
| Max drawdown | -19.4% | -17.7% | -16.7% |
| Costs included | yes | no | n/a |
| Dividends included | yes | yes | no |

**Is the outperformance due to the model? There is no evidence that it is.**

| Check | Result |
|---|---|
| Out-of-sample AUC (1,869 predictions) | 0.502, a coin flip is 0.500 |
| Placebo test: same probabilities, shuffled across stocks (200 runs) | median return 39.4%, median Sharpe 0.61 |
| Placebo runs with a Sharpe at least as good as the model | **23.4%** (threshold set beforehand: 5%) |

### What was fixed

An earlier version reported a cross-validated AUC of about 0.65. A review showed that the training target was misaligned: each row received the *same-month* return of the *next stock* in the table, instead of its own next-month return. After the fix, the AUC fell to about 0.50. The review also corrected look-ahead in the feature scaling and in the trade date, and added a unit test on the target.

### Reproduce

```bash
export PYTHONPATH=.
uv run python src/pipeline/etl.py
uv run python scripts/backtest_glissant.py cac40   # table 1
uv run python scripts/placebo.py cac40             # table 2, 15 to 20 minutes
```

Setup: monthly rebalancing, up to 10 stocks, transaction cost of 10 bps on turnover, management fee of 2% per year.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["⏰ GitHub Actions<br/>daily, Mon-Fri"] --> B["📥 Extract<br/>yfinance"]
    B --> C["⚙️ Transform<br/>indicators + monthly aggregation"]
    C --> D["🧪 Feature Engineering<br/>momentum, risk, liquidity"]
    D --> E["🤖 Champion Model<br/>XGBoost + LightGBM + Ridge"]
    E --> F["⚖️ Portfolio Optimization<br/>Black-Litterman + CVaR"]
    F --> G["📊 Backtest & Signals<br/>monthly rebalancing"]
    G --> H[("🤗 Hugging Face<br/>Dataset")]
    H --> I["🖥️ Streamlit Dashboard"]

    subgraph Training["Training pipeline (ml_pipeline.yml)"]
        direction LR
        T1["Optuna tuning<br/>purged CV"] --> T2["Walk-forward<br/>+ shadow test"] --> T3{"Promote?"}
        T3 -- yes --> T4[("MLflow<br/>champion")]
    end

    T4 -.-> E
```

The top row is the **daily inference pipeline**; the bottom box is the **training pipeline**, which only updates the production model when a challenger beats the champion.

👉 For a step-by-step breakdown of each stage, see [`docs/architecture.md`](docs/architecture.md).

### Main Components

| Layer | Responsibility | Location |
|---|---|---|
| Extraction | Market data download, validation, incremental update | `src/extract/` |
| Transform | Cleaning, daily indicators, monthly aggregation, Fama-French betas | `src/transform/` |
| Features | Momentum, mean reversion, risk-adjusted, liquidity, seasonality | `src/features/` |
| Models | Ensemble, purged CV, training, champion loading | `src/models/` |
| Pipeline | ETL, backtest, optimization, daily run | `src/pipeline/` |
| Presentation | Streamlit dashboard | `app.py` |

---

## 🧭 Design Choices

- **Purged CV with embargo**: monthly targets overlap in time, so a standard K-fold would leak future information into training. Purging and an embargo period prevent this.
- **Stacking with out-of-fold probabilities**: the meta-model is trained on OOF predictions only, so it never sees in-sample base-model outputs.
- **Black-Litterman**: ML probabilities are used as *views* on top of a market prior, which avoids the extreme weights that raw expected-return forecasts typically produce.
- **CVaR instead of variance**: equity returns have fat tails; minimizing Expected Shortfall targets the losses that actually matter.
- **Ledoit-Wolf shrinkage**: with ~40 assets and 252 daily observations, the sample covariance matrix is noisy. Shrinkage makes the optimization more stable.
- **Champion / challenger promotion**: a new model must pass walk-forward metrics and a shadow test (`SHARPE_THRESHOLD`, `MAX_DD_THRESHOLD`) before replacing the production model.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- Optional: `HF_TOKEN` for Hugging Face sync and registry access

### Installation

```bash
git clone https://github.com/SORADATA/Alphaedge-quant-analytics.git
cd Alphaedge-quant-analytics
uv sync --all-groups
export PYTHONPATH=.
```

### Usage

```bash
# Launch the dashboard
uv run streamlit run app.py

# Run the daily pipeline (extract -> features -> scoring -> optimization -> publish)
uv run python src/pipeline/daily_run.py

# Train a new challenger model
uv run python src/models/train.py
```

---

## 📂 Project Structure

```text
.
├── .github/workflows/        # daily update, weekly retraining, checks, release
├── config/markets/           # one YAML file per market
├── docs/                     # architecture.md and dashboard screenshots
├── scripts/                  # rolling backtest, placebo test, manual download
├── src/
│   ├── extract/              # market data download (yfinance)
│   ├── transform/            # cleaning, monthly aggregation
│   ├── features/             # alpha_features.py
│   ├── models/               # ensemble, purged CV, training, champion loading
│   ├── pipeline/             # etl, backtest, daily_run
│   └── utils/                # config, logging, metrics, helpers
├── tests/
├── app.py                    # Streamlit dashboard
├── const.py                  # global parameters and thresholds
├── pyproject.toml
└── uv.lock
```

---

## 🔧 Customization

### Add a new market

Create a new file in `config/markets/`, for example `sp500.yml`:

```yaml
market_name: "SP500"
benchmark_ticker: "^GSPC"
ff_region: "North_America_5_Factors"
tickers:
  - "AAPL"
  - "MSFT"
ticker_names:
  "AAPL": "Apple"
  "MSFT": "Microsoft"
```

`daily_run.py` loops over every market configuration, so the new market is picked up automatically. A dedicated model can be trained and stored in `src/models/<MARKET>/`.

### Key parameters

| Parameter | Role |
|---|---|
| `SHARPE_THRESHOLD` | Minimum Sharpe required for promotion |
| `MAX_DD_THRESHOLD` | Maximum drawdown allowed for promotion |
| `PROBA_MIN` | Minimum upside probability for a stock to be selected |
| `MAX_STOCKS_SELECT` | Maximum number of selected stocks |
| `MIN_STOCKS_OPTIM` | Minimum number of stocks required to run the optimizer |
| `TRANSACTION_COST` | Cost applied at each rebalance |
| `BACKTEST_YEARS` | Lookback window used in backtesting |

---

## ⚠️ Limitations

- **Survivorship bias**: the universe is based on current constituents, which flatters historical results.
- **Simplified execution**: no slippage, market impact or liquidity constraints beyond the flat transaction cost.
- **Data quality**: yfinance is a free source with occasional gaps and corporate-action errors.
- **Backtest overfitting risk**: hyperparameter tuning and repeated model selection on the same history can overstate performance.
- **Benchmark without dividends**: `^FCHI` is a price index, while stock returns include dividends, which penalizes the benchmark.
- **Single-market validation**: only the CAC40 went through the rolling backtest and the placebo test. The Nasdaq-100 and emerging markets configurations were not evaluated, and the latter mixes currencies.

---

## 🤝 Contributing

Contributions are welcome through issues, discussions and pull requests. See [CONTRIBUTING.md](CONTRIBUTING.md).

Before opening a PR:

```bash
uv run ruff check .
uv run ruff format . --check
uv run python -m pytest
```

---

## ⚠️ Disclaimer

This repository is for **educational and research purposes only**. It does not constitute financial advice, and past performance does not guarantee future results.

---

## 🙏 Acknowledgments

Developed as part of the **Master 2 - Statistics Expertise for Finance & Economics** program at **Université de Lorraine**.

Built on the open-source ecosystem around Streamlit, scikit-learn, XGBoost, LightGBM, PyPortfolioOpt, Optuna and MLflow.

---

<div align="center">

**Developed by [SORADATA](https://github.com/SORADATA)**

</div>