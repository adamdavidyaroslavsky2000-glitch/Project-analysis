#!/usr/bin/env python
"""
Predict customer churn and provide tailored advice based on feature values.

This module loads a trained churn model and exposes a function to make a
prediction for a single customer record. Beyond merely predicting churn,
the function analyses the input features to highlight potential drivers of
customer attrition and suggests actions to mitigate risk. The heuristics for
advice are based on common factors identified in churn datasets, such as high
monthly charges, low tenure, frequent complaints and low satisfaction scores【551534792409374†L24-L27】. These rules can be extended or adjusted as needed.

Example usage:

    from predict_with_advice import load_model, predict_churn_with_advice

    model = load_model('churn_model.joblib')
    sample = {
        'gender': 'Female',
        'age': 45,
        'senior_citizen': 0,
        'tenure_months': 12,
        'contract_type': 'Month-to-month',
        'payment_method': 'Electronic check',
        'customer_segment': 'Basic',
        'has_phone_service': 1,
        'has_internet_service': 1,
        'has_streaming_tv': 1,
        'has_streaming_movies': 0,
        'purchases_last_month': 2,
        'avg_purchase_value': 75.0,
        'satisfaction_score': 2,
        'complaints': 3,
        'support_tickets': 1,
        'monthly_charges': 80.0,
        'total_charges': 960.0
    }
    prob, advice = predict_churn_with_advice(model, sample)
    print(prob, advice)

"""

import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List


FEATURE_ORDER = [
    'gender', 'age', 'senior_citizen', 'tenure_months', 'contract_type',
    'payment_method', 'customer_segment', 'has_phone_service',
    'has_internet_service', 'has_streaming_tv', 'has_streaming_movies',
    'purchases_last_month', 'avg_purchase_value', 'satisfaction_score',
    'complaints', 'support_tickets', 'monthly_charges', 'total_charges'
]


def load_model(model_path: str):
    """Load a pre‑trained churn model from disk."""
    try:
        return joblib.load(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        # If model loading fails, return None and handle gracefully
        return None


def predict_churn_with_advice(model, record: Dict) -> Tuple[float, List[str]]:
    """
    Predict churn probability for a single record and return advice.

    Parameters
    ----------
    model : sklearn Pipeline
        The trained churn model containing preprocessing and classifier.
    record : dict
        A dictionary mapping feature names to values for a single customer.

    Returns
    -------
    float
        The predicted probability of churn (between 0 and 1).
    list of str
        A list of advice strings to reduce churn risk.
    """
    df = pd.DataFrame([record], columns=FEATURE_ORDER)
    prob = model.predict_proba(df)[0, 1]
    advice = []
    # Simple heuristics for advice
    if record.get('tenure_months', 0) < 6:
        advice.append('Customers with low tenure may benefit from onboarding programs or personalised support.')
    if record.get('satisfaction_score', 3) <= 2:
        advice.append('Consider improving product/service quality or offering incentives to increase satisfaction.')
    if record.get('complaints', 0) >= 2:
        advice.append('Address outstanding complaints promptly and proactively solicit feedback.')
    if record.get('monthly_charges', 0) > 80:
        advice.append('High monthly charges can drive churn; explore tailored discounts or bundle plans.')
    if record.get('contract_type') == 'Month-to-month':
        advice.append('Encourage the customer to switch to a longer contract with loyalty benefits.')
    if record.get('purchases_last_month', 0) < 1:
        advice.append('Increase engagement through targeted campaigns or cross‑selling to boost activity.')
    if not record.get('has_internet_service', 1):
        advice.append('Offer additional services (e.g., internet or streaming) to increase stickiness.')
    if record.get('customer_segment') in ('Basic', 'Silver'):
        advice.append('Upsell to higher segments by demonstrating added value and exclusive features.')
    return float(prob), advice


__all__ = ['load_model', 'predict_churn_with_advice']