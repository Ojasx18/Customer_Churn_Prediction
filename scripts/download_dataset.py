from __future__ import annotations

import argparse
import csv
import random
import urllib.request
from pathlib import Path


DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
OUTPUT_PATH = Path("data/raw/Telco-Customer-Churn.csv")


def download_real_dataset(output_path: Path) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "customer-churn-portfolio-project"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read()
        output_path.write_bytes(data)
        print(f"Downloaded real Telco dataset to {output_path} ({len(data)} bytes)")
        return True
    except Exception as exc:
        print(f"Could not download real dataset: {exc}")
        return False


def yes_no(probability: float) -> str:
    return "Yes" if random.random() < probability else "No"


def generate_synthetic_dataset(output_path: Path, rows: int = 7043) -> None:
    """Generate a drop-in synthetic dataset with Telco-like columns.

    This is only a fallback for development when the real IBM/Kaggle dataset is
    not available. Replace it with the real dataset before publishing results.
    """
    random.seed(42)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for index in range(rows):
            tenure = random.randint(0, 72)
            contract = random.choices(
                ["Month-to-month", "One year", "Two year"],
                weights=[0.55, 0.22, 0.23],
            )[0]
            internet = random.choices(
                ["DSL", "Fiber optic", "No"],
                weights=[0.34, 0.44, 0.22],
            )[0]
            senior = 1 if random.random() < 0.16 else 0
            monthly = round(random.uniform(20, 115), 2)

            service_probability = 0.65 if internet != "No" else 0.0
            online_security = "No internet service" if internet == "No" else yes_no(service_probability)
            online_backup = "No internet service" if internet == "No" else yes_no(service_probability)
            device_protection = "No internet service" if internet == "No" else yes_no(service_probability)
            tech_support = "No internet service" if internet == "No" else yes_no(service_probability)
            streaming_tv = "No internet service" if internet == "No" else yes_no(0.55)
            streaming_movies = "No internet service" if internet == "No" else yes_no(0.55)

            churn_score = -1.2
            churn_score += 1.2 if contract == "Month-to-month" else -0.8
            churn_score += 0.6 if internet == "Fiber optic" else 0.0
            churn_score += 0.4 if senior else 0.0
            churn_score += 0.5 if tech_support == "No" else -0.3
            churn_score += 0.4 if online_security == "No" else -0.2
            churn_score += 0.35 if monthly > 75 else 0.0
            churn_score += -0.03 * tenure
            churn_probability = 1 / (1 + pow(2.71828, -churn_score))

            writer.writerow(
                {
                    "customerID": f"SYN-{index:05d}",
                    "gender": random.choice(["Female", "Male"]),
                    "SeniorCitizen": senior,
                    "Partner": yes_no(0.48),
                    "Dependents": yes_no(0.30),
                    "tenure": tenure,
                    "PhoneService": "Yes",
                    "MultipleLines": random.choice(["Yes", "No", "No phone service"]),
                    "InternetService": internet,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": yes_no(0.60),
                    "PaymentMethod": random.choice(
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)",
                        ]
                    ),
                    "MonthlyCharges": monthly,
                    "TotalCharges": "" if tenure == 0 else round(monthly * tenure * random.uniform(0.92, 1.08), 2),
                    "Churn": yes_no(churn_probability),
                }
            )

    print(f"Generated synthetic Telco-like dataset at {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Overwrite existing dataset")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic fallback dataset")
    args = parser.parse_args()

    if OUTPUT_PATH.exists() and not args.force:
        print(f"Dataset already exists at {OUTPUT_PATH}")
        return

    if args.synthetic:
        generate_synthetic_dataset(OUTPUT_PATH)
        return

    if not download_real_dataset(OUTPUT_PATH):
        generate_synthetic_dataset(OUTPUT_PATH)


if __name__ == "__main__":
    main()

