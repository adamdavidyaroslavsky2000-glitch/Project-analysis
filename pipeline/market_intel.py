#!/usr/bin/env python3
"""
Market Intelligence Pipeline.
Fetches competitor data and market intelligence using Google CSE.
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
import yaml

from services.google_cse import GoogleCSEClient, search_competitors

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MarketIntelPipeline:
    """Pipeline for gathering market intelligence and competitor analysis."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize pipeline with configuration."""
        self.config_path = config_path
        self.config = self._load_config()
        self.output_file = self.config["pipeline"]["market_intel"]["output_file"]
        self.cse_client = GoogleCSEClient()
        
    def _load_config(self) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file {self.config_path} not found, using defaults")
            return self._get_default_config()
        except yaml.YAMLError as e:
            logger.error(f"Error parsing config file: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Get default configuration."""
        return {
            "pipeline": {
                "market_intel": {
                    "output_file": "project_context/market_intel.json",
                    "price_extraction": True,
                    "competitor_analysis": True
                }
            }
        }
    
    def _build_search_queries(self, context: Dict[str, Any]) -> List[str]:
        """Build search queries from project context."""
        queries = []
        
        # Domain-specific queries
        domain = context.get("domain", "SaaS")
        competitor_seeds = context.get("competitor_seeds", [])
        
        # Add competitor names
        for competitor in competitor_seeds[:5]:  # Limit to top 5
            queries.append(f'"{competitor}" pricing')
            queries.append(f'"{competitor}" alternatives')
        
        # Domain-specific terms
        domain_terms = {
            "SaaS": ["customer analytics", "retention platform", "churn prediction"],
            "E-commerce": ["ecommerce analytics", "retail analytics", "customer insights"],
            "Mobile App": ["mobile analytics", "app retention", "user engagement"],
            "Fintech": ["fintech analytics", "financial services", "banking analytics"]
        }
        
        base_terms = domain_terms.get(domain, ["analytics", "retention", "churn"])
        for term in base_terms:
            queries.append(f'"{term}" pricing')
            queries.append(f'"{term}" competitors')
        
        # Add region-specific queries
        region = context.get("region", "Global")
        if region != "Global":
            for term in base_terms:
                queries.append(f'"{term}" {region}')
        
        return queries
    
    def _extract_pricing_insights(self, results: List[Any]) -> Dict[str, Any]:
        """Extract pricing insights from search results."""
        pricing_data = []
        
        for result in results:
            if hasattr(result, 'price_numeric') and result.price_numeric:
                pricing_data.append({
                    "title": result.title,
                    "price": result.price_numeric,
                    "currency": getattr(result, 'currency', 'USD'),
                    "source": result.link
                })
        
        if not pricing_data:
            return {"price_band": "unknown", "price_range": None, "insights": []}
        
        # Calculate price statistics
        prices = [p["price"] for p in pricing_data]
        min_price = min(prices)
        max_price = max(prices)
        avg_price = sum(prices) / len(prices)
        
        # Determine price band
        if avg_price < 50:
            price_band = "low"
        elif avg_price < 200:
            price_band = "medium"
        else:
            price_band = "high"
        
        return {
            "price_band": price_band,
            "price_range": {"min": min_price, "max": max_price, "avg": avg_price},
            "pricing_data": pricing_data,
            "insights": [
                f"Average market price: ${avg_price:.2f}",
                f"Price range: ${min_price:.2f} - ${max_price:.2f}",
                f"Market positioning: {price_band} price band"
            ]
        }
    
    def _analyze_competitors(self, results: List[Any]) -> Dict[str, Any]:
        """Analyze competitor landscape."""
        competitors = []
        
        for result in results:
            competitor = {
                "name": result.title,
                "url": result.link,
                "description": result.snippet,
                "pricing": getattr(result, 'extracted_price', None),
                "price_numeric": getattr(result, 'price_numeric', None),
                "currency": getattr(result, 'currency', None)
            }
            competitors.append(competitor)
        
        # Categorize competitors
        direct_competitors = []
        indirect_competitors = []
        
        for comp in competitors:
            # Simple heuristics for categorization
            if any(keyword in comp["description"].lower() for keyword in 
                   ["analytics", "retention", "churn", "customer"]):
                direct_competitors.append(comp)
            else:
                indirect_competitors.append(comp)
        
        return {
            "total_competitors": len(competitors),
            "direct_competitors": direct_competitors,
            "indirect_competitors": indirect_competitors,
            "market_saturation": "high" if len(competitors) > 10 else "medium" if len(competitors) > 5 else "low"
        }
    
    def _generate_market_insights(self, context: Dict[str, Any], 
                                pricing_insights: Dict[str, Any], 
                                competitor_analysis: Dict[str, Any]) -> List[str]:
        """Generate market insights and recommendations."""
        insights = []
        
        domain = context.get("domain", "SaaS")
        price_band = pricing_insights.get("price_band", "unknown")
        
        # Domain-specific insights
        if domain == "SaaS":
            insights.append("SaaS market is highly competitive with focus on user experience")
            insights.append("Key differentiators: ease of use, integration capabilities, pricing")
        elif domain == "E-commerce":
            insights.append("E-commerce analytics focus on conversion optimization")
            insights.append("Key metrics: cart abandonment, customer lifetime value, retention")
        elif domain == "Mobile App":
            insights.append("Mobile app analytics emphasize user engagement and retention")
            insights.append("Key metrics: DAU/MAU, session duration, feature adoption")
        elif domain == "Fintech":
            insights.append("Fintech requires strong security and compliance focus")
            insights.append("Key metrics: AUM, transaction volume, regulatory compliance")
        
        # Price band insights
        if price_band == "low":
            insights.append("Low-price market segment - focus on volume and efficiency")
        elif price_band == "medium":
            insights.append("Mid-market segment - balance features and pricing")
        elif price_band == "high":
            insights.append("Premium market segment - focus on value and ROI")
        
        # Competitor insights
        market_saturation = competitor_analysis.get("market_saturation", "medium")
        if market_saturation == "high":
            insights.append("Highly competitive market - differentiation is critical")
        elif market_saturation == "low":
            insights.append("Emerging market opportunity - first-mover advantage possible")
        
        return insights
    
    def gather_market_intelligence(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Gather market intelligence based on project context.
        
        Args:
            context: Project context from intake pipeline
            
        Returns:
            Dict: Market intelligence data
        """
        logger.info("Gathering market intelligence...")
        
        # Build search queries
        queries = self._build_search_queries(context)
        logger.info(f"Built {len(queries)} search queries")
        
        # Search for competitors
        all_results = []
        for query in queries[:10]:  # Limit to 10 queries to avoid rate limits
            results = self.cse_client.search_competitors([query], n=5)
            all_results.extend(results)
        
        # Remove duplicates
        seen_links = set()
        unique_results = []
        for result in all_results:
            if result.link not in seen_links:
                seen_links.add(result.link)
                unique_results.append(result)
        
        logger.info(f"Found {len(unique_results)} unique competitor results")
        
        # Extract pricing insights
        pricing_insights = self._extract_pricing_insights(unique_results)
        
        # Analyze competitors
        competitor_analysis = self._analyze_competitors(unique_results)
        
        # Generate market insights
        market_insights = self._generate_market_insights(context, pricing_insights, competitor_analysis)
        
        # Compile market intelligence
        market_intel = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "version": "1.0",
                "source": "market_intel_pipeline",
                "queries_used": len(queries),
                "results_found": len(unique_results)
            },
            "context": context,
            "pricing_insights": pricing_insights,
            "competitor_analysis": competitor_analysis,
            "market_insights": market_insights,
            "raw_results": [
                {
                    "title": result.title,
                    "link": result.link,
                    "snippet": result.snippet,
                    "extracted_price": getattr(result, 'extracted_price', None),
                    "price_numeric": getattr(result, 'price_numeric', None),
                    "currency": getattr(result, 'currency', None)
                }
                for result in unique_results
            ]
        }
        
        # Save market intelligence
        self._save_market_intel(market_intel)
        
        logger.info(f"Market intelligence gathered. Data saved to {self.output_file}")
        return market_intel
    
    def _save_market_intel(self, market_intel: Dict[str, Any]) -> None:
        """Save market intelligence to JSON file."""
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        
        with open(self.output_file, 'w') as f:
            json.dump(market_intel, f, indent=2)
        
        logger.info(f"Market intelligence saved to {self.output_file}")
    
    def load_market_intel(self) -> Optional[Dict[str, Any]]:
        """Load existing market intelligence from file."""
        if not os.path.exists(self.output_file):
            return None
        
        try:
            with open(self.output_file, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.error(f"Error loading market intelligence: {e}")
            return None

def gather_market_intelligence(context: Dict[str, Any], 
                             output_file: str = "project_context/market_intel.json") -> Dict[str, Any]:
    """
    Convenience function for gathering market intelligence.
    
    Args:
        context: Project context
        output_file: Output file path
        
    Returns:
        Dict: Market intelligence data
    """
    pipeline = MarketIntelPipeline()
    return pipeline.gather_market_intelligence(context)

if __name__ == "__main__":
    # Test the pipeline
    test_context = {
        "domain": "SaaS",
        "competitor_seeds": ["mixpanel", "amplitude", "gainsight"],
        "region": "Global",
        "pricing_model": "subscription"
    }
    
    result = gather_market_intelligence(test_context)
    print("Market Intelligence:")
    print(json.dumps(result, indent=2))
