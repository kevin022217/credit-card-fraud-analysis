# Credit Card Fraud Analysis

## Overview
This project analyzes credit card transaction data to identify patterns associated with fraudulent activity. The goal is to understand how fraud differs from legitimate transactions and highlight potential risk indicators.

## Dataset
- Source: OpenML creditcard dataset (ID: 1597)
- Total Transactions: 284,807
- Fraud Cases: 492 (~0.17%)
- Note: Features V1–V28 are anonymized using PCA for privacy
- The dataset is automatically downloaded in the script (no manual download required)

## Tools & Dependencies
- Python 3.12
- pandas
- matplotlib
- scipy
- certifi
- urllib (built-in)
- pathlib (built-in)
- ssl (built-in)

## Key Analysis

### 1. Fraud Distribution
- Fraud is extremely rare (~0.17% of transactions)
- Dataset is highly imbalanced, reflecting real-world fraud scenarios

### 2. Transaction Amount Analysis
- Average fraud transaction: ~$122
- Average non-fraud transaction: ~$88
- Fraudulent transactions tend to be higher in value

### 3. Fraud Rate by Amount Range
- Highest fraud rate observed in $500–$1000 range (~0.42%)
- Mid-to-high value transactions show increased fraud risk

## Visualization

![Fraud Rate by Amount](images/fraud_rate_by_amount.png)

## Key Insights
- Fraudulent transactions are rare but measurable
- Higher-value transactions tend to carry more risk
- Specific transaction ranges show elevated fraud rates

## Project Structure

- credit-card-fraud-analysis/
  - data/
    - amount_range_fraud_summary.csv
  - notebooks/
    - fraud_analysis.py
  - images/
    - fraud_rate_by_amount.png
  - sql/
  - README.md

## How to Run

1. Clone the repository:
git clone <your-repo-url>
cd credit-card-fraud-analysis

2. Install dependencies:
pip install pandas matplotlib scipy certifi

3. Run the analysis:
python notebooks/fraud_analysis.py

## Notes
- The dataset is downloaded automatically from OpenML when the script runs
- Output files (CSV + visualization) are saved locally in the data/ and images/ folders