import ssl
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

import certifi
import matplotlib.pyplot as plt
import pandas as pd
from scipy.io import arff

# OpenML credit card fraud dataset (dataset ID 1597)
DATA_URL = "https://www.openml.org/data/download/1673544/phpKo8OWT"
DOWNLOAD_TIMEOUT_SECONDS = 60

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"


def load_data(url: str = DATA_URL) -> pd.DataFrame:
    """Download the OpenML ARFF dataset and return it as a DataFrame."""
    ssl_context = ssl.create_default_context(cafile=certifi.where())

    with urlopen(
        url,
        context=ssl_context,
        timeout=DOWNLOAD_TIMEOUT_SECONDS,
    ) as response:
        raw_data = response.read().decode("utf-8")

    data, _ = arff.loadarff(StringIO(raw_data))
    df = pd.DataFrame(data)

    # OpenML stores the class labels as bytes in the ARFF file.
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.decode("utf-8")

    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Display basic information for a quick data-quality check."""
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns)
    print("\nFirst 5 rows:")
    print(df.head())


def check_fraud_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return the transaction count and percentage for each class."""
    counts = df["Class"].value_counts().reindex(["0", "1"], fill_value=0)
    distribution = pd.DataFrame(
        {
            "Transactions": counts,
            "Percentage": (counts / len(df) * 100).round(3),
        }
    ).rename(index={"0": "Legitimate", "1": "Fraud"})

    print("\nFraud Distribution:")
    print(distribution)
    return distribution


def analyze_transaction_amount(df: pd.DataFrame) -> pd.DataFrame:
    """Compare count and amount statistics for fraud and legitimate classes."""
    transaction_type = df["Class"].map({"0": "Legitimate", "1": "Fraud"})
    summary = (
        df.assign(Transaction_Type=transaction_type)
        .groupby("Transaction_Type", sort=False)["Amount"]
        .agg(
            Transactions="count",
            Mean_Amount="mean",
            Median_Amount="median",
            Minimum_Amount="min",
            Maximum_Amount="max",
        )
        .round(2)
    )

    DATA_DIR.mkdir(exist_ok=True)
    summary.to_csv(DATA_DIR / "transaction_amount_summary.csv")

    print("\nTransaction Amount Summary:")
    print(summary)
    return summary


def analyze_amount_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate fraud rate by amount range and save the table and chart."""
    print("\nFraud by Amount Range:")

    bins = [-0.001, 25, 50, 100, 250, 500, 1000, float("inf")]
    labels = [
        "0-25",
        "25-50",
        "50-100",
        "100-250",
        "250-500",
        "500-1000",
        "1000+",
    ]

    amount_bins = pd.cut(
        df["Amount"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    result = pd.crosstab(amount_bins, df["Class"], dropna=False)
    result = result.reindex(index=labels, columns=["0", "1"], fill_value=0)
    result = result.rename(columns={"0": "Legitimate", "1": "Fraud"})
    result["Total_Transactions"] = result["Legitimate"] + result["Fraud"]
    result["Fraud_Rate_Pct"] = (
        result["Fraud"] / result["Total_Transactions"] * 100
    ).round(3)
    result.index.name = "Amount_Range"

    DATA_DIR.mkdir(exist_ok=True)
    IMAGES_DIR.mkdir(exist_ok=True)
    result.to_csv(DATA_DIR / "amount_range_fraud_summary.csv")

    print(result)

    figure, axis = plt.subplots(figsize=(10, 6))
    bars = axis.bar(
        result.index.astype(str),
        result["Fraud_Rate_Pct"],
        color="#c23b3b",
    )
    axis.set_title("Fraud Rate by Transaction Amount Range")
    axis.set_xlabel("Transaction amount range ($)")
    axis.set_ylabel("Fraud rate (%)")
    axis.tick_params(axis="x", rotation=35)
    axis.grid(axis="y", alpha=0.25)

    for bar, total in zip(bars, result["Total_Transactions"]):
        height = bar.get_height()
        axis.annotate(
            f"{height:.3f}%\nn={total:,}",
            (bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 4),
            textcoords="offset points",
        )

    figure.tight_layout()
    figure.savefig(
        IMAGES_DIR / "fraud_rate_by_amount.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)
    return result


def main() -> None:
    """Run the full exploratory analysis pipeline."""
    df = load_data(DATA_URL)
    inspect_data(df)
    check_fraud_distribution(df)
    analyze_transaction_amount(df)
    analyze_amount_ranges(df)


if __name__ == "__main__":
    main()
