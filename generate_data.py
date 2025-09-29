#!/usr/bin/env python
"""
Utility script to generate a synthetic customer churn dataset.

This script produces multiple CSV files containing synthetic customer data for the
purpose of training a churn prediction model. The generated data roughly
follows patterns observed in publicly available churn datasets. For example,
features include demographic information (e.g., gender, age, senior citizen
indicator), customer tenure, billing information (monthly/total charges),
subscription details (contract type, payment method, services subscribed to),
behavioural metrics (number of purchases, average purchase value, number of
complaints) and satisfaction scores. A churn label is assigned based on a
probabilistic model that combines these factors. Higher tenure, higher
satisfaction scores and more services correlate with lower churn, while high
monthly charges, many complaints and month‑to‑month contracts increase churn
likelihood【638956523105113†L29-L32】【551534792409374†L24-L27】.

Usage:
    python generate_data.py --output_dir data --num_files 20 --rows_per_file 60000

The script writes `num_files` CSV files into the specified output directory.
Each file will contain `rows_per_file` rows, resulting in a total number of
`num_files * rows_per_file` records.

Important:
 - The random seed is fixed for reproducibility.
 - The generated customer IDs are unique across all files.
 - Class imbalance is controlled by adjusting the intercept in the logit
   computation; by default the overall churn rate is around 20–25%.

"""

import argparse
import os
import numpy as np
import pandas as pd
from typing import List


def logistic(x: np.ndarray) -> np.ndarray:
    """Compute the logistic function for an array."""
    return 1 / (1 + np.exp(-x))


def generate_dataframe(start_id: int, n_rows: int, random_state: np.random.RandomState) -> pd.DataFrame:
    """
    Generate a DataFrame of synthetic customer data.

    Parameters
    ----------
    start_id : int
        The starting index for the customer_id field. IDs increment by 1.
    n_rows : int
        Number of rows to generate.
    random_state : np.random.RandomState
        Random state for reproducibility.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the synthetic data.
    """
    # Define categorical options
    genders = np.array(["Male", "Female"])
    contract_types = np.array(["Month-to-month", "One year", "Two year"])
    payment_methods = np.array([
        "Electronic check", "Mailed check", "Bank transfer", "Credit card"
    ])
    customer_segments = np.array(["Basic", "Silver", "Gold", "Platinum"])

    # Generate base features
    customer_id = [f"C{idx:08d}" for idx in range(start_id, start_id + n_rows)]
    gender = random_state.choice(genders, size=n_rows)
    age = random_state.randint(18, 80, size=n_rows)  # 18–79
    senior_citizen = (age >= 65).astype(int)
    tenure_months = random_state.randint(0, 73, size=n_rows)  # 0–72 months
    contract_type = random_state.choice(contract_types, size=n_rows, p=[0.6, 0.25, 0.15])
    payment_method = random_state.choice(payment_methods, size=n_rows)
    customer_segment = random_state.choice(customer_segments, size=n_rows, p=[0.5, 0.25, 0.15, 0.10])

    # Services indicators
    has_phone_service = random_state.binomial(1, 0.9, size=n_rows)
    has_internet_service = random_state.binomial(1, 0.8, size=n_rows)
    has_streaming_tv = random_state.binomial(1, 0.5, size=n_rows) * has_internet_service
    has_streaming_movies = random_state.binomial(1, 0.5, size=n_rows) * has_internet_service

    # Behavioural metrics
    purchases_last_month = random_state.poisson(3, size=n_rows)
    # Average purchase value depends on segment
    avg_purchase_value = random_state.normal(
        loc=np.where(customer_segment == "Platinum", 200,
                     np.where(customer_segment == "Gold", 150,
                              np.where(customer_segment == "Silver", 100, 50))),
        scale=20,
        size=n_rows
    )
    avg_purchase_value = np.maximum(avg_purchase_value, 5)  # ensure non-negative

    satisfaction_score = random_state.randint(1, 6, size=n_rows)  # 1–5
    complaints = random_state.poisson(0.5, size=n_rows)
    support_tickets = random_state.poisson(0.3, size=n_rows)

    # Billing
    base_charge = 20 + 5 * has_phone_service + 15 * has_internet_service
    # Add streaming service charges
    streaming_charge = 5 * has_streaming_tv + 5 * has_streaming_movies
    # Segment premium influences monthly charge
    segment_charge = np.where(customer_segment == "Platinum", 25,
                              np.where(customer_segment == "Gold", 15,
                                       np.where(customer_segment == "Silver", 10, 0)))
    monthly_charges = base_charge + streaming_charge + segment_charge + random_state.normal(0, 5, size=n_rows)
    monthly_charges = np.maximum(monthly_charges, 10)
    total_charges = monthly_charges * tenure_months + random_state.normal(0, 50, size=n_rows)
    total_charges = np.maximum(total_charges, 0)

    # Compute churn probability using a logistic model
    # Initialise logit with an intercept; adjust to control base churn rate.
    # Setting the intercept closer to zero increases the overall churn rate. A
    # value of -1 tends to produce roughly 20–25 % churn in the synthetic data.
    logit = 0.0
    # Age effect: slightly higher churn for younger customers
    logit += 0.01 * (35 - age) / 10
    # Tenure: longer tenure decreases churn
    logit -= 0.02 * tenure_months
    # Monthly charges: higher charges slightly increase churn
    logit += 0.005 * (monthly_charges - 50)
    # Complaints: more complaints increase churn
    logit += 0.3 * complaints
    # Satisfaction: higher satisfaction decreases churn
    logit -= 0.5 * satisfaction_score
    # Purchases: more purchases decrease churn
    logit -= 0.1 * purchases_last_month
    # Contract type effect
    logit += np.where(contract_type == "Month-to-month", 0.7,
                      np.where(contract_type == "One year", -0.5, -0.8))
    # Payment method: electronic check has slightly higher churn
    logit += np.where(payment_method == "Electronic check", 0.3, 0.0)
    # Customer segment: Basic higher churn, Platinum lower
    logit += np.where(customer_segment == "Basic", 0.5,
                      np.where(customer_segment == "Silver", 0.1,
                               np.where(customer_segment == "Gold", -0.2, -0.5)))
    # Internet service presence decreases churn slightly
    logit -= 0.2 * has_internet_service
    # Compute probabilities
    churn_prob = logistic(logit)
    churn = random_state.binomial(1, churn_prob)

    data = pd.DataFrame({
        "customer_id": customer_id,
        "gender": gender,
        "age": age,
        "senior_citizen": senior_citizen,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "customer_segment": customer_segment,
        "has_phone_service": has_phone_service,
        "has_internet_service": has_internet_service,
        "has_streaming_tv": has_streaming_tv,
        "has_streaming_movies": has_streaming_movies,
        "purchases_last_month": purchases_last_month,
        "avg_purchase_value": avg_purchase_value,
        "satisfaction_score": satisfaction_score,
        "complaints": complaints,
        "support_tickets": support_tickets,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "churn": churn
    })
    return data


def main(output_dir: str, num_files: int, rows_per_file: int, seed: int = 42) -> None:
    """Generate multiple CSV files containing synthetic customer churn data."""
    os.makedirs(output_dir, exist_ok=True)
    random_state = np.random.RandomState(seed)
    total_rows = num_files * rows_per_file
    current_id = 1
    for i in range(num_files):
        df = generate_dataframe(current_id, rows_per_file, random_state)
        file_path = os.path.join(output_dir, f"customer_churn_{i+1:02d}.csv")
        df.to_csv(file_path, index=False)
        current_id += rows_per_file
        print(f"Generated {file_path} with {rows_per_file} rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic customer churn datasets.")
    parser.add_argument("--output_dir", type=str, default="data", help="Directory to save the generated CSV files.")
    parser.add_argument("--num_files", type=int, default=20, help="Number of CSV files to generate.")
    parser.add_argument("--rows_per_file", type=int, default=60000, help="Number of rows per CSV file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()
    main(args.output_dir, args.num_files, args.rows_per_file, args.seed)