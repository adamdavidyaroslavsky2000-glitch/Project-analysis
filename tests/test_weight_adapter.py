#!/usr/bin/env python3
"""
Unit tests for weight adapter functionality.
"""

import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from training.weight_adapter import WeightAdapter, adapt_weights

class TestWeightAdapter(unittest.TestCase):
    """Test weight adapter functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.adapter = WeightAdapter()
        
        # Create test data
        np.random.seed(42)
        n_samples = 1000
        
        self.test_df = pd.DataFrame({
            "mrr": np.random.uniform(50, 500, n_samples),
            "customer_segment": np.random.choice(["Premium", "Standard", "Basic"], n_samples),
            "tenure_months": np.random.uniform(1, 60, n_samples),
            "monthly_charges": np.random.uniform(30, 300, n_samples),
            "churn": np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        })
        
        self.test_y = self.test_df["churn"].values
        
        self.test_context = {
            "domain": "SaaS",
            "pricing_model": "subscription"
        }
    
    def test_compute_sample_weights(self):
        """Test sample weight computation."""
        sample_weights = self.adapter.compute_sample_weights(
            self.test_df, self.test_context, "medium"
        )
        
        self.assertIsInstance(sample_weights, np.ndarray)
        self.assertEqual(len(sample_weights), len(self.test_df))
        self.assertTrue(np.all(sample_weights > 0))
        self.assertTrue(np.all(sample_weights >= 0.5))  # Minimum weight
    
    def test_compute_class_weights(self):
        """Test class weight computation."""
        class_weights = self.adapter.compute_class_weights(
            self.test_y, self.test_context, "medium"
        )
        
        self.assertIsInstance(class_weights, dict)
        self.assertIn(0, class_weights)
        self.assertIn(1, class_weights)
        self.assertGreater(class_weights[1], class_weights[0])  # Positive class should have higher weight
    
    def test_calibrate_threshold(self):
        """Test threshold calibration."""
        # Create mock probabilities
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.8, 0.2, 0.9, 0.3, 0.7, 0.4, 0.6, 0.5, 0.8])
        
        threshold = self.adapter.calibrate_threshold(y_true, y_prob, beta=2.0)
        
        self.assertIsInstance(threshold, float)
        self.assertGreaterEqual(threshold, 0.05)
        self.assertLessEqual(threshold, 0.95)
    
    def test_optimize_f_beta(self):
        """Test F-beta optimization."""
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.8, 0.2, 0.9, 0.3, 0.7, 0.4, 0.6, 0.5, 0.8])
        
        threshold = self.adapter._optimize_f_beta(y_true, y_prob, beta=2.0)
        
        self.assertIsInstance(threshold, float)
        self.assertGreaterEqual(threshold, 0.05)
        self.assertLessEqual(threshold, 0.95)
    
    def test_optimize_precision_recall(self):
        """Test precision-recall optimization."""
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.8, 0.2, 0.9, 0.3, 0.7, 0.4, 0.6, 0.5, 0.8])
        
        threshold = self.adapter._optimize_precision_recall(y_true, y_prob)
        
        self.assertIsInstance(threshold, float)
        self.assertGreaterEqual(threshold, 0.05)
        self.assertLessEqual(threshold, 0.95)
    
    def test_adapt_weights(self):
        """Test full weight adaptation."""
        market_intel = {
            "pricing_insights": {
                "price_band": "medium"
            }
        }
        
        result = self.adapter.adapt_weights(
            self.test_df, self.test_y, self.test_context, market_intel
        )
        
        self.assertIn("metadata", result)
        self.assertIn("sample_weights", result)
        self.assertIn("class_weights", result)
        self.assertIn("price_band", result)
        self.assertIn("threshold_optimization", result)
        
        # Check sample weights
        sample_weights = result["sample_weights"]
        self.assertIn("values", sample_weights)
        self.assertIn("statistics", sample_weights)
        
        # Check class weights
        class_weights = result["class_weights"]
        self.assertIn(0, class_weights)
        self.assertIn(1, class_weights)
    
    def test_domain_specific_weights(self):
        """Test domain-specific weight adjustments."""
        # Test different domains
        domains = ["SaaS", "E-commerce", "Mobile App", "Fintech"]
        
        for domain in domains:
            context = {"domain": domain, "pricing_model": "subscription"}
            sample_weights = self.adapter.compute_sample_weights(
                self.test_df, context, "medium"
            )
            
            self.assertIsInstance(sample_weights, np.ndarray)
            self.assertEqual(len(sample_weights), len(self.test_df))
            self.assertTrue(np.all(sample_weights > 0))
    
    def test_price_band_weights(self):
        """Test price band weight adjustments."""
        price_bands = ["low", "medium", "high"]
        
        for price_band in price_bands:
            sample_weights = self.adapter.compute_sample_weights(
                self.test_df, self.test_context, price_band
            )
            
            self.assertIsInstance(sample_weights, np.ndarray)
            self.assertEqual(len(sample_weights), len(self.test_df))
            self.assertTrue(np.all(sample_weights > 0))
    
    def test_segment_weights(self):
        """Test customer segment weight adjustments."""
        # Test with different segment distributions
        test_df_segments = self.test_df.copy()
        test_df_segments["customer_segment"] = ["Premium"] * 100 + ["Standard"] * 800 + ["Basic"] * 100
        
        sample_weights = self.adapter.compute_sample_weights(
            test_df_segments, self.test_context, "medium"
        )
        
        self.assertIsInstance(sample_weights, np.ndarray)
        self.assertEqual(len(sample_weights), len(test_df_segments))
        self.assertTrue(np.all(sample_weights > 0))
        
        # Premium customers should have higher weights
        premium_weights = sample_weights[:100]
        basic_weights = sample_weights[-100:]
        
        self.assertGreater(np.mean(premium_weights), np.mean(basic_weights))

class TestIntegration(unittest.TestCase):
    """Test integration with other components."""
    
    def test_adapt_weights_integration(self):
        """Test integration with adapt_weights function."""
        # Create test data
        np.random.seed(42)
        n_samples = 500
        
        test_df = pd.DataFrame({
            "mrr": np.random.uniform(50, 500, n_samples),
            "customer_segment": np.random.choice(["Premium", "Standard", "Basic"], n_samples),
            "tenure_months": np.random.uniform(1, 60, n_samples),
            "monthly_charges": np.random.uniform(30, 300, n_samples),
            "churn": np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        })
        
        test_y = test_df["churn"].values
        test_context = {"domain": "SaaS", "pricing_model": "subscription"}
        test_market_intel = {"pricing_insights": {"price_band": "medium"}}
        
        result = adapt_weights(test_df, test_y, test_context, test_market_intel)
        
        self.assertIn("metadata", result)
        self.assertIn("sample_weights", result)
        self.assertIn("class_weights", result)
        self.assertIn("price_band", result)
        
        # Check that weights are reasonable
        sample_weights = result["sample_weights"]["values"]
        self.assertTrue(np.all(sample_weights > 0))
        self.assertTrue(np.all(sample_weights <= 5.0))  # Reasonable upper bound

if __name__ == '__main__':
    unittest.main()
