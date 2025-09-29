#!/usr/bin/env python3
"""
SHAP Explainability Module.
Computes SHAP values for model explanations and feature importance.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not available. Install with: pip install shap")

class SHAPExplainer:
    """SHAP explainer for model interpretability."""
    
    def __init__(self, model_path: str = "churn_model.joblib"):
        """Initialize SHAP explainer with trained model."""
        self.model_path = model_path
        self.model = None
        self.explainer = None
        self.feature_names = None
        
        if SHAP_AVAILABLE:
            self._load_model()
        else:
            logger.warning("SHAP not available. Using mock explanations.")
    
    def _load_model(self) -> None:
        """Load trained model from file."""
        try:
            self.model = joblib.load(self.model_path)
            logger.info(f"Model loaded from {self.model_path}")
            
            # Extract feature names from model
            if hasattr(self.model, 'feature_names_in_'):
                self.feature_names = self.model.feature_names_in_.tolist()
            else:
                logger.warning("Feature names not available in model")
                
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.model = None
    
    def _create_mock_explainer(self) -> None:
        """Create mock explainer for testing."""
        class MockExplainer:
            def __init__(self, model):
                self.model = model
            
            def shap_values(self, X):
                # Mock SHAP values
                n_samples, n_features = X.shape
                return np.random.normal(0, 0.1, (n_samples, n_features))
        
        self.explainer = MockExplainer(self.model)
        logger.info("Mock SHAP explainer created")
    
    def _create_explainer(self, X_sample: np.ndarray) -> None:
        """Create SHAP explainer for the model."""
        if not SHAP_AVAILABLE:
            self._create_mock_explainer()
            return
        
        try:
            # Create explainer based on model type
            if hasattr(self.model, 'predict_proba'):
                # For tree-based models, use TreeExplainer
                self.explainer = shap.TreeExplainer(self.model)
                logger.info("TreeExplainer created for tree-based model")
            else:
                # For other models, use KernelExplainer
                self.explainer = shap.KernelExplainer(self.model.predict_proba, X_sample)
                logger.info("KernelExplainer created for non-tree model")
                
        except Exception as e:
            logger.error(f"Error creating SHAP explainer: {e}")
            self._create_mock_explainer()
    
    def explain_prediction(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Explain a single prediction using SHAP values.
        
        Args:
            X: Input features for prediction
            feature_names: Names of features
            
        Returns:
            Dict: SHAP explanation results
        """
        if self.model is None:
            return self._get_mock_explanation(X, feature_names)
        
        try:
            # Create explainer if not exists
            if self.explainer is None:
                self._create_explainer(X)
            
            # Get SHAP values
            if hasattr(self.explainer, 'shap_values'):
                shap_values = self.explainer.shap_values(X)
            else:
                shap_values = self.explainer(X).values
            
            # Handle multi-class case
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class values
            
            # Get feature names
            if feature_names is None:
                feature_names = self.feature_names or [f"feature_{i}" for i in range(X.shape[1])]
            
            # Create explanation
            explanation = {
                "shap_values": shap_values.tolist(),
                "feature_names": feature_names,
                "feature_importance": self._get_feature_importance(shap_values, feature_names),
                "top_features": self._get_top_features(shap_values, feature_names, top_k=5),
                "explanation_text": self._generate_explanation_text(shap_values, feature_names)
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Error explaining prediction: {e}")
            return self._get_mock_explanation(X, feature_names)
    
    def explain_batch(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Explain a batch of predictions using SHAP values.
        
        Args:
            X: Input features for predictions
            feature_names: Names of features
            
        Returns:
            Dict: Batch SHAP explanation results
        """
        if self.model is None:
            return self._get_mock_batch_explanation(X, feature_names)
        
        try:
            # Create explainer if not exists
            if self.explainer is None:
                self._create_explainer(X)
            
            # Get SHAP values for batch
            if hasattr(self.explainer, 'shap_values'):
                shap_values = self.explainer.shap_values(X)
            else:
                shap_values = self.explainer(X).values
            
            # Handle multi-class case
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class values
            
            # Get feature names
            if feature_names is None:
                feature_names = self.feature_names or [f"feature_{i}" for i in range(X.shape[1])]
            
            # Calculate global feature importance
            global_importance = np.abs(shap_values).mean(axis=0)
            
            # Create batch explanation
            explanation = {
                "shap_values": shap_values.tolist(),
                "feature_names": feature_names,
                "global_importance": global_importance.tolist(),
                "feature_importance": self._get_feature_importance(global_importance, feature_names),
                "top_features": self._get_top_features(global_importance, feature_names, top_k=10),
                "sample_count": len(X),
                "explanation_summary": self._generate_batch_summary(shap_values, feature_names)
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Error explaining batch: {e}")
            return self._get_mock_batch_explanation(X, feature_names)
    
    def _get_feature_importance(self, shap_values: np.ndarray, feature_names: List[str]) -> Dict[str, float]:
        """Get feature importance from SHAP values."""
        if len(shap_values.shape) == 1:
            # Single sample
            importance = np.abs(shap_values)
        else:
            # Multiple samples
            importance = np.abs(shap_values).mean(axis=0)
        
        return dict(zip(feature_names, importance.tolist()))
    
    def _get_top_features(self, shap_values: np.ndarray, feature_names: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """Get top K features by importance."""
        if len(shap_values.shape) == 1:
            # Single sample
            importance = np.abs(shap_values)
        else:
            # Multiple samples
            importance = np.abs(shap_values).mean(axis=0)
        
        # Sort by importance
        sorted_indices = np.argsort(importance)[::-1]
        
        top_features = []
        for i in range(min(top_k, len(feature_names))):
            idx = sorted_indices[i]
            top_features.append({
                "feature": feature_names[idx],
                "importance": float(importance[idx]),
                "rank": i + 1
            })
        
        return top_features
    
    def _generate_explanation_text(self, shap_values: np.ndarray, feature_names: List[str]) -> str:
        """Generate human-readable explanation text."""
        if len(shap_values.shape) == 1:
            # Single sample
            importance = np.abs(shap_values)
            values = shap_values
        else:
            # Multiple samples
            importance = np.abs(shap_values).mean(axis=0)
            values = shap_values.mean(axis=0)
        
        # Get top 3 features
        top_indices = np.argsort(importance)[::-1][:3]
        
        explanations = []
        for i, idx in enumerate(top_indices):
            feature = feature_names[idx]
            value = values[idx]
            importance_val = importance[idx]
            
            if value > 0:
                explanations.append(f"{feature} increases churn risk by {value:.3f}")
            else:
                explanations.append(f"{feature} decreases churn risk by {abs(value):.3f}")
        
        return "Top factors: " + "; ".join(explanations)
    
    def _generate_batch_summary(self, shap_values: np.ndarray, feature_names: List[str]) -> str:
        """Generate summary for batch explanations."""
        global_importance = np.abs(shap_values).mean(axis=0)
        top_indices = np.argsort(global_importance)[::-1][:5]
        
        summary = "Global feature importance (top 5): "
        top_features = []
        for idx in top_indices:
            top_features.append(f"{feature_names[idx]} ({global_importance[idx]:.3f})")
        
        return summary + ", ".join(top_features)
    
    def _get_mock_explanation(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get mock explanation for testing."""
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Generate mock SHAP values
        shap_values = np.random.normal(0, 0.1, X.shape[1])
        
        return {
            "shap_values": shap_values.tolist(),
            "feature_names": feature_names,
            "feature_importance": self._get_feature_importance(shap_values, feature_names),
            "top_features": self._get_top_features(shap_values, feature_names, top_k=5),
            "explanation_text": "Mock explanation - install SHAP for real explanations",
            "mock": True
        }
    
    def _get_mock_batch_explanation(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get mock batch explanation for testing."""
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Generate mock SHAP values
        shap_values = np.random.normal(0, 0.1, X.shape)
        
        return {
            "shap_values": shap_values.tolist(),
            "feature_names": feature_names,
            "global_importance": np.abs(shap_values).mean(axis=0).tolist(),
            "feature_importance": self._get_feature_importance(shap_values, feature_names),
            "top_features": self._get_top_features(shap_values, feature_names, top_k=10),
            "sample_count": len(X),
            "explanation_summary": "Mock batch explanation - install SHAP for real explanations",
            "mock": True
        }
    
    def save_explanation(self, explanation: Dict[str, Any], output_path: str) -> None:
        """Save explanation to JSON file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(explanation, f, indent=2)
        
        logger.info(f"Explanation saved to {output_path}")

def explain_prediction(X: np.ndarray, model_path: str = "churn_model.joblib", 
                      feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Convenience function for explaining a single prediction.
    
    Args:
        X: Input features for prediction
        model_path: Path to trained model
        feature_names: Names of features
        
    Returns:
        Dict: SHAP explanation results
    """
    explainer = SHAPExplainer(model_path)
    return explainer.explain_prediction(X, feature_names)

def explain_batch(X: np.ndarray, model_path: str = "churn_model.joblib", 
                 feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Convenience function for explaining a batch of predictions.
    
    Args:
        X: Input features for predictions
        model_path: Path to trained model
        feature_names: Names of features
        
    Returns:
        Dict: Batch SHAP explanation results
    """
    explainer = SHAPExplainer(model_path)
    return explainer.explain_batch(X, feature_names)

if __name__ == "__main__":
    # Test the SHAP explainer
    import numpy as np
    
    # Create test data
    X_test = np.random.rand(5, 10)
    feature_names = [f"feature_{i}" for i in range(10)]
    
    # Test single prediction
    explanation = explain_prediction(X_test[0], feature_names=feature_names)
    print("Single Prediction Explanation:")
    print(json.dumps(explanation, indent=2))
    
    # Test batch prediction
    batch_explanation = explain_batch(X_test, feature_names=feature_names)
    print("\nBatch Explanation:")
    print(json.dumps(batch_explanation, indent=2))
