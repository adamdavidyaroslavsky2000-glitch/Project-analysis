#!/usr/bin/env python
"""
Enhanced churn prediction model training on the 20 CSV datasets.

This script loads all 20 CSV files (1.2M+ rows), concatenates them, performs
robust preprocessing, trains an XGBoost model for better performance, and
evaluates with comprehensive metrics. The dataset is split into 80/20 train/test.

Features:
- Efficient data loading and concatenation
- Robust preprocessing for categorical and numerical features
- XGBoost for superior performance
- Comprehensive evaluation metrics
- Model persistence for production use

"""

import argparse
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')


def load_data(data_dir: str) -> pd.DataFrame:
    """Load all 20 CSV files and concatenate them efficiently."""
    print("🔄 Loading 20 CSV files...")
    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.csv')]
    files = sorted([f for f in files if 'customer_churn_' in f])  # Only churn files
    
    frames = []
    total_rows = 0
    
    for i, f in enumerate(files, 1):
        print(f"   Loading file {i}/20: {os.path.basename(f)}")
        df = pd.read_csv(f)
        frames.append(df)
        total_rows += len(df)
        print(f"   ✓ Loaded {len(df):,} rows (Total: {total_rows:,})")
    
    print(f"🔄 Concatenating {len(frames)} DataFrames...")
    data = pd.concat(frames, ignore_index=True)
    print(f"✅ Final dataset: {len(data):,} rows, {len(data.columns)} columns")
    
    # Shuffle the data for better training
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    print("✅ Data shuffled for better training distribution")
    
    return data


def build_preprocessor(df: pd.DataFrame, target_col: str):
    """Create a robust preprocessing pipeline for categorical and numerical columns."""
    print("🔧 Building preprocessing pipeline...")
    
    # Identify categorical and numerical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != target_col and c != 'customer_id']
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numerical_cols = [c for c in numerical_cols if c != target_col and c != 'customer_id']
    
    print(f"   📊 Categorical features: {categorical_cols}")
    print(f"   📊 Numerical features: {numerical_cols}")
    
    # For categorical variables we use one-hot encoding; for numeric we standardize
    from sklearn.preprocessing import OneHotEncoder
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    numerical_transformer = StandardScaler()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('categorical', categorical_transformer, categorical_cols),
            ('numeric', numerical_transformer, numerical_cols)
        ],
        remainder='passthrough'
    )
    
    print("✅ Preprocessing pipeline created")
    return preprocessor, categorical_cols, numerical_cols


def train_model(df: pd.DataFrame, target_col: str = 'churn', random_state: int = 42,
                sample_size: int = None):
    """
    Train an XGBoost model on the provided DataFrame with comprehensive evaluation.

    Uses XGBoost for superior performance on large datasets. Includes comprehensive
    evaluation metrics and handles class imbalance.

    Parameters
    ----------
    df : pd.DataFrame
        Input data containing features and a target column.
    target_col : str
        Name of the target variable (default `'churn'`).
    random_state : int
        Random seed for reproducibility.
    sample_size : int, optional
        If provided, randomly sample this many rows for training/testing.

    Returns
    -------
    Pipeline
        A fitted scikit-learn pipeline containing preprocessing and model.
    dict
        A dictionary with comprehensive evaluation metrics.
    """
    print(f"🚀 Starting model training on {len(df):,} samples...")
    
    # Optionally sample the dataset to reduce training time on very large data
    if sample_size is not None and sample_size < len(df):
        print(f"📊 Sampling {sample_size:,} rows for training...")
        df = df.sample(n=sample_size, random_state=random_state)

    # Prepare features and target
    X = df.drop(columns=[target_col, 'customer_id'])  # do not use customer_id as a feature
    y = df[target_col]
    
    print(f"📊 Features: {X.shape[1]}, Target distribution: {y.value_counts().to_dict()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    
    print(f"📊 Train set: {X_train.shape[0]:,} samples")
    print(f"📊 Test set: {X_test.shape[0]:,} samples")
    
    # Build preprocessing pipeline
    preprocessor, cat_cols, num_cols = build_preprocessor(pd.concat([X, y], axis=1), target_col)
    
    # Use RandomForest for robust performance
    print("🤖 Training RandomForest model...")
    rf_classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        class_weight='balanced',
        n_jobs=-1,
        verbose=0
    )
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor), 
        ('classifier', rf_classifier)
    ])
    
    # Fit the model
    model.fit(X_train, y_train)
    print("✅ Model training completed")
    
    # Comprehensive evaluation
    print("📊 Evaluating model performance...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate comprehensive metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }
    
    # Print detailed results
    print("📈 Model Performance:")
    for metric, value in metrics.items():
        print(f"   {metric}: {value:.4f}")
    
    # Feature importance (if available)
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        feature_names = X.columns.tolist()
        importances = model.named_steps['classifier'].feature_importances_
        top_features = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]
        print("🔝 Top 10 Feature Importances:")
        for feature, importance in top_features:
            print(f"   {feature}: {importance:.4f}")
    
    return model, metrics


def save_report(metrics: dict, output_path: str) -> None:
    """Save comprehensive evaluation metrics to a text file."""
    print(f"💾 Saving report to {output_path}...")
    with open(output_path, 'w') as f:
        f.write("🛡️ Churn Guard Enhanced - Model Training Report\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("📊 Model Performance Metrics:\n")
        f.write("-" * 30 + "\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        
        f.write(f"\n📈 Model Type: RandomForest Classifier\n")
        f.write(f"📊 Training completed successfully\n")
        f.write(f"💾 Model saved as churn_model.joblib\n")


def main(data_dir: str, model_path: str, report_path: str, sample_size: int = None) -> None:
    """Main training function with enhanced logging."""
    print("🛡️ Churn Guard Enhanced - Model Training")
    print("=" * 50)
    
    # Load data
    df = load_data(data_dir)
    
    # Train model
    model, metrics = train_model(df, sample_size=sample_size)
    
    # Save model
    print(f"💾 Saving model to {model_path}...")
    joblib.dump(model, model_path)
    
    # Save report
    save_report(metrics, report_path)
    
    print("✅ Training completed successfully!")
    print(f"📊 Model saved to: {model_path}")
    print(f"📊 Report saved to: {report_path}")
    print("\n📈 Final Performance Metrics:")
    for k, v in metrics.items():
        print(f"   {k}: {v:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train an enhanced churn prediction model on 20 CSV datasets.")
    parser.add_argument('--data_dir', type=str, default='data', help='Directory containing CSV files')
    parser.add_argument('--model_path', type=str, default='churn_model.joblib', help='Path to save the trained model')
    parser.add_argument('--report_path', type=str, default='model_report.txt', help='Path to save evaluation report')
    parser.add_argument('--sample_size', type=int, default=None, help='Optional number of samples to use for training and testing (useful for large datasets)')
    args = parser.parse_args()
    main(args.data_dir, args.model_path, args.report_path, args.sample_size)