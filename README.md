# 🤖 AI Stock Prediction Dashboard

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen)]()

&gt; **Real-time stock price prediction using Deep Learning with live visualization**

![Dashboard Preview](assets/dashboard_preview.png)

---

## 📋 Table of Contents

- [Features](#-features)
- [Demo](#-demo)
- [Installation](#-installation)
- [Usage](#-usage)
- [Architecture](#-architecture)
- [API Integration](#-api-integration)
- [Hyperparameter Tuning](#-hyperparameter-tuning)
- [Future Roadmap](#-future-roadmap)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✨ Features

### 🔴 Live Dashboard Components

| Component | Description |
|-----------|-------------|
| **Neural Network Viz** | Real-time neuron activation with connection weights (Green=Positive, Red=Negative) |
| **Feature Box Plots** | Distribution statistics of 6 technical indicators |
| **Live Price Chart** | Color-coded price trends (Green=Up, Red=Down) |
| **Prediction Chart** | Model predictions vs actual price with accuracy markers |
| **Performance Metrics** | Win rate, confidence, loss, and hyperparameter display |
| **Live Annotations** | Current iteration, price, loss, and accuracy values |

### 📊 Technical Indicators (Features)

1. **Price Return (%)** - Current vs previous close
2. **Volume Change (%)** - Trading activity change
3. **RSI (0-100)** - Overbought (&gt;70) / Oversold (&lt;30)
4. **MACD** - Trend momentum indicator
5. **Bollinger Position** - Price position in volatility bands
6. **High-Low Range (%)** - Daily volatility measure

---

## 🎥 Demo

```bash
# Run the dashboard
python dynamic_nn.py