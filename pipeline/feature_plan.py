#!/usr/bin/env python3
"""
Feature Planning Pipeline.
Creates feature engineering plans based on project context and market intelligence.
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeaturePlanPipeline:
    """Pipeline for creating feature engineering plans."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize pipeline with configuration."""
        self.config_path = config_path
        self.config = self._load_config()
        self.output_file = self.config["pipeline"]["feature_plan"]["output_file"]
        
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
                "feature_plan": {
                    "output_file": "pipeline/feature_plan.yaml",
                    "include_derived_features": True
                }
            }
        }
    
    def _get_domain_features(self, domain: str) -> List[Dict[str, Any]]:
        """Get domain-specific feature engineering suggestions."""
        domain_features = {
            "SaaS": [
                {
                    "name": "usage_intensity_score",
                    "description": "Normalized usage intensity based on feature adoption",
                    "formula": "logins_last_30d / max_possible_logins",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "feature_adoption_rate",
                    "description": "Percentage of available features used",
                    "formula": "used_features / total_features",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "engagement_trend",
                    "description": "Trend in user engagement over time",
                    "formula": "slope(usage_last_30d)",
                    "type": "derived",
                    "importance": "medium"
                },
                {
                    "name": "support_pressure_score",
                    "description": "Normalized support ticket pressure",
                    "formula": "support_tickets / tenure_months",
                    "type": "derived",
                    "importance": "high"
                }
            ],
            "E-commerce": [
                {
                    "name": "purchase_frequency_score",
                    "description": "Normalized purchase frequency",
                    "formula": "purchases_last_month / avg_purchase_frequency",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "cart_abandonment_risk",
                    "description": "Risk of cart abandonment based on behavior",
                    "formula": "abandoned_carts / total_carts",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "product_affinity_score",
                    "description": "Affinity for specific product categories",
                    "formula": "category_purchases / total_purchases",
                    "type": "derived",
                    "importance": "medium"
                },
                {
                    "name": "price_sensitivity_score",
                    "description": "Sensitivity to price changes",
                    "formula": "price_change_response / price_change_magnitude",
                    "type": "derived",
                    "importance": "high"
                }
            ],
            "Mobile App": [
                {
                    "name": "session_quality_score",
                    "description": "Quality of user sessions",
                    "formula": "session_duration * feature_usage / max_possible",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "retention_momentum",
                    "description": "Momentum in user retention",
                    "formula": "current_retention / historical_retention",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "crash_impact_score",
                    "description": "Impact of app crashes on user experience",
                    "formula": "crash_rate * session_importance",
                    "type": "derived",
                    "importance": "medium"
                },
                {
                    "name": "feature_discovery_rate",
                    "description": "Rate of new feature discovery",
                    "formula": "new_features_used / total_features",
                    "type": "derived",
                    "importance": "medium"
                }
            ],
            "Fintech": [
                {
                    "name": "transaction_velocity",
                    "description": "Velocity of financial transactions",
                    "formula": "transactions_last_30d / account_age",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "risk_score",
                    "description": "Financial risk assessment",
                    "formula": "risk_factors_weighted_sum",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "compliance_score",
                    "description": "Compliance with financial regulations",
                    "formula": "compliance_checks_passed / total_checks",
                    "type": "derived",
                    "importance": "high"
                },
                {
                    "name": "asset_growth_rate",
                    "description": "Rate of asset growth",
                    "formula": "current_assets / initial_assets",
                    "type": "derived",
                    "importance": "medium"
                }
            ]
        }
        
        return domain_features.get(domain, [])
    
    def _get_market_based_features(self, market_intel: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get features based on market intelligence."""
        features = []
        
        # Price-based features
        pricing_insights = market_intel.get("pricing_insights", {})
        if pricing_insights.get("price_range"):
            features.append({
                "name": "price_index_vs_market",
                "description": "Customer's price relative to market average",
                "formula": "customer_price / market_avg_price",
                "type": "derived",
                "importance": "high"
            })
        
        # Competitor-based features
        competitor_analysis = market_intel.get("competitor_analysis", {})
        if competitor_analysis.get("total_competitors", 0) > 0:
            features.append({
                "name": "competitive_pressure_score",
                "description": "Pressure from competitive landscape",
                "formula": "competitor_count / market_saturation_factor",
                "type": "derived",
                "importance": "medium"
            })
        
        return features
    
    def _get_context_based_features(self, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get features based on project context."""
        features = []
        
        # KPI-based features
        kpis = context.get("kpis", [])
        for kpi in kpis:
            if "NRR" in kpi or "Net Revenue Retention" in kpi:
                features.append({
                    "name": "nrr_proxy",
                    "description": "Proxy for Net Revenue Retention",
                    "formula": "revenue_growth / churn_impact",
                    "type": "derived",
                    "importance": "high"
                })
            elif "Logo Churn" in kpi:
                features.append({
                    "name": "logo_churn_risk",
                    "description": "Risk of logo churn",
                    "formula": "account_health_score",
                    "type": "derived",
                    "importance": "high"
                })
        
        # Risk factor-based features
        risk_factors = context.get("risk_factors", [])
        for risk in risk_factors:
            if "engagement" in risk.lower():
                features.append({
                    "name": "engagement_risk_score",
                    "description": "Risk based on engagement patterns",
                    "formula": "engagement_trend * usage_intensity",
                    "type": "derived",
                    "importance": "high"
                })
            elif "support" in risk.lower():
                features.append({
                    "name": "support_risk_score",
                    "description": "Risk based on support interactions",
                    "formula": "support_tickets / satisfaction_score",
                    "type": "derived",
                    "importance": "high"
                })
        
        return features
    
    def create_feature_plan(self, context: Dict[str, Any], 
                          market_intel: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Create feature engineering plan based on context and market intelligence.
        
        Args:
            context: Project context
            market_intel: Market intelligence data
            
        Returns:
            Dict: Feature engineering plan
        """
        logger.info("Creating feature engineering plan...")
        
        domain = context.get("domain", "SaaS")
        
        # Get domain-specific features
        domain_features = self._get_domain_features(domain)
        
        # Get market-based features
        market_features = []
        if market_intel:
            market_features = self._get_market_based_features(market_intel)
        
        # Get context-based features
        context_features = self._get_context_based_features(context)
        
        # Combine all features
        all_features = domain_features + market_features + context_features
        
        # Create feature plan
        feature_plan = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "version": "1.0",
                "source": "feature_plan_pipeline",
                "domain": domain
            },
            "context": context,
            "market_intel": market_intel,
            "feature_engineering": {
                "derived_features": all_features,
                "feature_selection": {
                    "high_importance": [f for f in all_features if f.get("importance") == "high"],
                    "medium_importance": [f for f in all_features if f.get("importance") == "medium"],
                    "low_importance": [f for f in all_features if f.get("importance") == "low"]
                },
                "feature_groups": {
                    "usage_features": [f for f in all_features if "usage" in f.get("name", "").lower()],
                    "engagement_features": [f for f in all_features if "engagement" in f.get("name", "").lower()],
                    "support_features": [f for f in all_features if "support" in f.get("name", "").lower()],
                    "financial_features": [f for f in all_features if "price" in f.get("name", "").lower() or "revenue" in f.get("name", "").lower()],
                    "risk_features": [f for f in all_features if "risk" in f.get("name", "").lower()]
                }
            },
            "implementation": {
                "preprocessing_steps": [
                    "Handle missing values",
                    "Normalize numerical features",
                    "Encode categorical features",
                    "Create derived features"
                ],
                "feature_engineering_steps": [
                    "Calculate usage intensity scores",
                    "Compute engagement metrics",
                    "Derive risk scores",
                    "Create market comparison features"
                ],
                "validation_steps": [
                    "Check feature correlation",
                    "Validate feature importance",
                    "Test feature stability"
                ]
            }
        }
        
        # Save feature plan
        self._save_feature_plan(feature_plan)
        
        logger.info(f"Feature plan created. Plan saved to {self.output_file}")
        return feature_plan
    
    def _save_feature_plan(self, feature_plan: Dict[str, Any]) -> None:
        """Save feature plan to YAML file."""
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        
        with open(self.output_file, 'w') as f:
            yaml.dump(feature_plan, f, default_flow_style=False, indent=2)
        
        logger.info(f"Feature plan saved to {self.output_file}")
    
    def load_feature_plan(self) -> Optional[Dict[str, Any]]:
        """Load existing feature plan from file."""
        if not os.path.exists(self.output_file):
            return None
        
        try:
            with open(self.output_file, 'r') as f:
                return yaml.safe_load(f)
        except (yaml.YAMLError, FileNotFoundError) as e:
            logger.error(f"Error loading feature plan: {e}")
            return None

def create_feature_plan(context: Dict[str, Any], 
                       market_intel: Optional[Dict[str, Any]] = None,
                       output_file: str = "pipeline/feature_plan.yaml") -> Dict[str, Any]:
    """
    Convenience function for creating feature plans.
    
    Args:
        context: Project context
        market_intel: Market intelligence data
        output_file: Output file path
        
    Returns:
        Dict: Feature engineering plan
    """
    pipeline = FeaturePlanPipeline()
    return pipeline.create_feature_plan(context, market_intel)

if __name__ == "__main__":
    # Test the pipeline
    test_context = {
        "domain": "SaaS",
        "kpis": ["NRR", "Logo Churn"],
        "risk_factors": ["Low engagement", "High support tickets"],
        "pricing_model": "subscription"
    }
    
    test_market_intel = {
        "pricing_insights": {
            "price_range": {"min": 29, "max": 299, "avg": 150}
        },
        "competitor_analysis": {
            "total_competitors": 15
        }
    }
    
    result = create_feature_plan(test_context, test_market_intel)
    print("Feature Plan:")
    print(json.dumps(result, indent=2))
