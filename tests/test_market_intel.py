#!/usr/bin/env python3
"""
Unit tests for market intelligence functionality.
"""

import unittest
import json
import tempfile
import os
from unittest.mock import patch, MagicMock

from services.google_cse import GoogleCSEClient, search_competitors
from pipeline.market_intel import MarketIntelPipeline, gather_market_intelligence

class TestGoogleCSE(unittest.TestCase):
    """Test Google Custom Search Engine functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.client = GoogleCSEClient()
    
    def test_mock_search(self):
        """Test mock search functionality."""
        query_terms = ["customer analytics", "retention platform"]
        results = self.client.search_competitors(query_terms, n=5)
        
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 5)
        
        if results:
            result = results[0]
            self.assertIn("title", result)
            self.assertIn("link", result)
            self.assertIn("snippet", result)
    
    def test_price_extraction(self):
        """Test price extraction from text."""
        test_texts = [
            "Starting at $49/month with enterprise features",
            "Pricing from $29/user/month",
            "Enterprise-grade platform with custom pricing",
            "€29 per user per month",
            "£19.99 monthly subscription"
        ]
        
        for text in test_texts:
            price_info = self.client._extract_price(text)
            if price_info:
                self.assertIn("price_numeric", price_info)
                self.assertIn("currency", price_info)
                self.assertIsInstance(price_info["price_numeric"], float)
    
    def test_text_cleaning(self):
        """Test text cleaning functionality."""
        dirty_text = "  About:   Leading   SaaS   platform  "
        clean_text = self.client._clean_text(dirty_text)
        
        self.assertEqual(clean_text, "Leading SaaS platform")
        self.assertNotIn("About:", clean_text)

class TestMarketIntelPipeline(unittest.TestCase):
    """Test market intelligence pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.pipeline = MarketIntelPipeline()
    
    def test_build_search_queries(self):
        """Test search query building."""
        context = {
            "domain": "SaaS",
            "competitor_seeds": ["mixpanel", "amplitude"],
            "region": "Global"
        }
        
        queries = self.pipeline._build_search_queries(context)
        
        self.assertIsInstance(queries, list)
        self.assertGreater(len(queries), 0)
        
        # Check that competitor seeds are included
        query_text = " ".join(queries)
        self.assertIn("mixpanel", query_text.lower())
        self.assertIn("amplitude", query_text.lower())
    
    def test_extract_pricing_insights(self):
        """Test pricing insights extraction."""
        mock_results = [
            {
                "title": "Competitor 1",
                "link": "https://example1.com",
                "snippet": "Starting at $49/month",
                "price_numeric": 49.0,
                "currency": "USD"
            },
            {
                "title": "Competitor 2",
                "link": "https://example2.com",
                "snippet": "Pricing from $29/month",
                "price_numeric": 29.0,
                "currency": "USD"
            }
        ]
        
        insights = self.pipeline._extract_pricing_insights(mock_results)
        
        self.assertIn("price_band", insights)
        self.assertIn("price_range", insights)
        self.assertIn("pricing_data", insights)
        
        if insights["price_range"]:
            self.assertIn("min", insights["price_range"])
            self.assertIn("max", insights["price_range"])
            self.assertIn("avg", insights["price_range"])
    
    def test_analyze_competitors(self):
        """Test competitor analysis."""
        mock_results = [
            {
                "title": "Direct Competitor",
                "link": "https://direct.com",
                "snippet": "Customer analytics platform for retention",
                "pricing": "$49/month"
            },
            {
                "title": "Indirect Competitor",
                "link": "https://indirect.com",
                "snippet": "General business software",
                "pricing": "Not available"
            }
        ]
        
        analysis = self.pipeline._analyze_competitors(mock_results)
        
        self.assertIn("total_competitors", analysis)
        self.assertIn("direct_competitors", analysis)
        self.assertIn("indirect_competitors", analysis)
        self.assertIn("market_saturation", analysis)
        
        self.assertEqual(analysis["total_competitors"], 2)
        self.assertGreater(len(analysis["direct_competitors"]), 0)
    
    def test_generate_market_insights(self):
        """Test market insights generation."""
        context = {
            "domain": "SaaS",
            "pricing_model": "subscription"
        }
        
        pricing_insights = {
            "price_band": "medium",
            "price_range": {"min": 29, "max": 299, "avg": 150}
        }
        
        competitor_analysis = {
            "total_competitors": 15,
            "market_saturation": "high"
        }
        
        insights = self.pipeline._generate_market_insights(
            context, pricing_insights, competitor_analysis
        )
        
        self.assertIsInstance(insights, list)
        self.assertGreater(len(insights), 0)
        
        # Check for domain-specific insights
        insights_text = " ".join(insights).lower()
        self.assertIn("saas", insights_text)

class TestIntegration(unittest.TestCase):
    """Test integration between components."""
    
    def test_gather_market_intelligence_integration(self):
        """Test full market intelligence gathering."""
        context = {
            "domain": "SaaS",
            "competitor_seeds": ["mixpanel", "amplitude"],
            "region": "Global",
            "pricing_model": "subscription"
        }
        
        # Mock the Google CSE client to avoid API calls
        with patch('pipeline.market_intel.GoogleCSEClient') as mock_client:
            mock_instance = MagicMock()
            mock_instance.search_competitors.return_value = [
                {
                    "title": "Test Competitor",
                    "link": "https://test.com",
                    "snippet": "Test analytics platform $49/month",
                    "price_numeric": 49.0,
                    "currency": "USD"
                }
            ]
            mock_client.return_value = mock_instance
            
            result = gather_market_intelligence(context)
            
            self.assertIn("metadata", result)
            self.assertIn("context", result)
            self.assertIn("pricing_insights", result)
            self.assertIn("competitor_analysis", result)
            self.assertIn("market_insights", result)

if __name__ == '__main__':
    unittest.main()
