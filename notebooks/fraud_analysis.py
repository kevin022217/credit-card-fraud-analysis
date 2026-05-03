from io import StringIO
from pathlib import Path
from urllib.request import urlopen
import ssl
import certifi

import matplotlib.pyplot as plt
import pandas as pd
from scipy.io import arff


# OpenML dataset URL (credit card fraud dataset)
DATA_URL = "https://www.openml.org/data/download/1673544/phpKo8OWT"

# Define project directories (works regardless of user machine)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"


def load_data(url):
    """
    Downloads dataset from OpenML and converts it into a pandas DataFrame.
    Handles SSL certificate issues and decodes ARFF format.
    """
    # Create SSL context using trusted certificates (fixes Mac SSL error)
    ssl_context = ssl.create_default_context(cafile=certifi.where())

    # Download raw dataset
    response = urlopen(url, context=ssl_context)
    raw_data = response.read().decode("utf-8")

    # Load ARFF data into pandas
    data, meta = arff.loadarff(StringIO(raw_data))
    df = pd.DataFrame(data)

    # Convert byte columns (b'0', b'1') to normal strings ('0', '1')
    for col in df.select_dtypes([object]):
        df[col] = df[col].str.decode("utf-8")

    return df


def inspect_data(df):
    """
    Displays basic dataset information for quick inspection.
    """
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns)
    print("\nFirst 5 rows:")
    print(df.head())


def check_fraud_distribution(df):
    """
    Analyzes distribution of fraud vs non-fraud transactions.
    """
    print("\nUnique values in Class:")
    print(df["Class"].unique())

    print("\nFraud Counts:")
    print(df["Class"].value_counts())

    print("\nFraud Percentage:")
    print(df["Class"].value_counts(normalize=True) * 100)


def analyze_transaction_amount(df):
    """
    Compares average transaction amounts between fraud and non-fraud.
    """
    print("\nAverage Transaction Amount:")

    fraud_avg = df[df["Class"] == "1"]["Amount"].mean()
    non_fraud_avg = df[df["Class"] == "0"]["Amount"].mean()

    print("Fraud Avg:", round(fraud_avg, 2))
    print("Non-Fraud Avg:", round(non_fraud_avg, 2))


def analyze_amount_ranges(df):
    """
    Groups transactions into amount ranges and calculates fraud rate per range.
    Also saves results and visualization.
    """
    print("\nFraud by Amount Range:")

    # Define custom bins for transaction amounts
    bins = [0, 25, 50, 100, 250, 500, 1000, df["Amount"].max()]
    labels = ["0-25", "25-50", "50-100", "100-250", "250-500", "500-1000", "1000+"]

    # Create new column categorizing transactions into bins
    df["Amount_Bin"] = pd.cut(
        df["Amount"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    # Count transactions per bin and class
    result = df.groupby(["Amount_Bin", "Class"]).size().unstack(fill_value=0)

    # Calculate totals and fraud rate
    result["Total"] = result["0"] + result["1"]
    result["Fraud_Rate_%"] = ((result["1"] / result["Total"]) * 100).round(3)

    # Ensure output folders exist
    DATA_DIR.mkdir(exist_ok=True)
    IMAGES_DIR.mkdir(exist_ok=True)

    # Save summary table
    result.to_csv(DATA_DIR / "amount_range_fraud_summary.csv")

    print(result)

    # Create visualization of fraud rate by amount range
    plt.figure()
    result["Fraud_Rate_%"].plot(kind="bar")
    plt.title("Fraud Rate by Transaction Amount Range")
    plt.xlabel("Amount Range")
    plt.ylabel("Fraud Rate (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()

    # Save chart image
    plt.savefig(IMAGES_DIR / "fraud_rate_by_amount.png")
    plt.show()


def main():
    """
    Main execution function that runs the full analysis pipeline.
    """
    df = load_data(DATA_URL)
    inspect_data(df)
    check_fraud_distribution(df)
    analyze_transaction_amount(df)
    analyze_amount_ranges(df)


if __name__ == "__main__":
    main()