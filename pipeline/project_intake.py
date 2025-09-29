#!/usr/bin/env python3
"""
Project Intake Pipeline.
Processes project briefs and extracts structured context.
"""

import os
import json
import logging
from typing import Dict, Any, Optional
from datetime import datetime
import yaml

from services.llm_client import analyze_project_brief

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProjectIntakePipeline:
    """Pipeline for processing project briefs and extracting context."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize pipeline with configuration."""
        self.config_path = config_path
        self.config = self._load_config()
        self.output_file = self.config["pipeline"]["project_intake"]["output_file"]
        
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
                "project_intake": {
                    "output_file": "project_context/context.json",
                    "validation_required": True
                }
            }
        }
    
    def _validate_context(self, context: Dict[str, Any]) -> bool:
        """Validate extracted context."""
        required_fields = ["domain", "kpis", "competitor_seeds", "pricing_model"]
        
        for field in required_fields:
            if field not in context or not context[field]:
                logger.error(f"Missing required field: {field}")
                return False
        
        # Validate domain
        valid_domains = ["SaaS", "E-commerce", "Mobile App", "Fintech", "Healthcare", "Education"]
        if context["domain"] not in valid_domains:
            logger.warning(f"Unknown domain: {context['domain']}")
        
        # Validate pricing model
        valid_models = ["subscription", "one-time", "freemium", "tiered", "usage-based"]
        if context["pricing_model"] not in valid_models:
            logger.warning(f"Unknown pricing model: {context['pricing_model']}")
        
        return True
    
    def _enrich_context(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Enrich context with additional metadata."""
        enriched = context.copy()
        
        # Add metadata
        enriched["metadata"] = {
            "created_at": datetime.now().isoformat(),
            "version": "1.0",
            "source": "project_intake_pipeline"
        }
        
        # Add domain-specific enrichments
        domain = context.get("domain", "SaaS")
        
        if domain == "SaaS":
            enriched["domain_specific"] = {
                "key_metrics": ["MRR", "ARR", "NRR", "Logo Churn", "Net Revenue Retention"],
                "common_features": ["usage_analytics", "feature_adoption", "user_engagement"],
                "churn_drivers": ["low_usage", "support_issues", "pricing_sensitivity", "competition"]
            }
        elif domain == "E-commerce":
            enriched["domain_specific"] = {
                "key_metrics": ["Customer Lifetime Value", "Purchase Frequency", "Cart Abandonment"],
                "common_features": ["purchase_history", "browsing_behavior", "product_affinity"],
                "churn_drivers": ["price_sensitivity", "product_quality", "shipping_issues", "competition"]
            }
        elif domain == "Mobile App":
            enriched["domain_specific"] = {
                "key_metrics": ["DAU", "MAU", "Retention Rate", "Session Duration"],
                "common_features": ["app_opens", "feature_usage", "crash_reports", "user_feedback"],
                "churn_drivers": ["poor_performance", "lack_of_engagement", "competition", "technical_issues"]
            }
        elif domain == "Fintech":
            enriched["domain_specific"] = {
                "key_metrics": ["Assets Under Management", "Transaction Volume", "Customer Acquisition Cost"],
                "common_features": ["transaction_history", "account_activity", "risk_scores"],
                "churn_drivers": ["regulatory_issues", "security_concerns", "fees", "competition"]
            }
        else:
            enriched["domain_specific"] = {
                "key_metrics": ["Customer Satisfaction", "Retention Rate", "Revenue"],
                "common_features": ["usage_data", "support_interactions", "feedback"],
                "churn_drivers": ["dissatisfaction", "competition", "pricing", "technical_issues"]
            }
        
        # Add price band estimation
        pricing_model = context.get("pricing_model", "subscription")
        enriched["price_band"] = self._estimate_price_band(context)
        
        return enriched
    
    def _estimate_price_band(self, context: Dict[str, Any]) -> str:
        """Estimate price band based on context."""
        domain = context.get("domain", "SaaS")
        pricing_model = context.get("pricing_model", "subscription")
        
        # Simple heuristics for price band estimation
        if domain == "Fintech":
            return "high"
        elif domain == "SaaS" and pricing_model == "subscription":
            return "medium"
        elif domain == "E-commerce":
            return "low"
        elif domain == "Mobile App":
            return "low"
        else:
            return "medium"
    
    def process_brief(self, brief: str, additional_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Process project brief and extract structured context.
        
        Args:
            brief: Project brief text
            additional_context: Additional context to merge
            
        Returns:
            Dict: Structured context
        """
        logger.info("Processing project brief...")
        
        # Analyze brief with LLM
        context = analyze_project_brief(brief)
        
        # Merge additional context if provided
        if additional_context:
            context.update(additional_context)
        
        # Validate context
        if not self._validate_context(context):
            raise ValueError("Context validation failed")
        
        # Enrich context
        enriched_context = self._enrich_context(context)
        
        # Save context
        self._save_context(enriched_context)
        
        logger.info(f"Project intake completed. Context saved to {self.output_file}")
        return enriched_context
    
    def _save_context(self, context: Dict[str, Any]) -> None:
        """Save context to JSON file."""
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        
        with open(self.output_file, 'w') as f:
            json.dump(context, f, indent=2)
        
        logger.info(f"Context saved to {self.output_file}")
    
    def load_context(self) -> Optional[Dict[str, Any]]:
        """Load existing context from file."""
        if not os.path.exists(self.output_file):
            return None
        
        try:
            with open(self.output_file, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.error(f"Error loading context: {e}")
            return None

def process_project_brief(brief: str, output_file: str = "project_context/context.json") -> Dict[str, Any]:
    """
    Convenience function for processing project briefs.
    
    Args:
        brief: Project brief text
        output_file: Output file path
        
    Returns:
        Dict: Structured context
    """
    pipeline = ProjectIntakePipeline()
    return pipeline.process_brief(brief)

if __name__ == "__main__":
    # Test the pipeline
    test_brief = """
    We're a SaaS company building a customer analytics platform for e-commerce businesses.
    Our main competitors are Mixpanel and Amplitude. We use a subscription model with
    pricing from $29/month to $299/month. Our main KPIs are NRR and logo churn.
    We're seeing churn mainly from small businesses who find our product too complex.
    We need to focus on user onboarding and feature adoption.
    """
    
    result = process_project_brief(test_brief)
    print("Processed Context:")
    print(json.dumps(result, indent=2))
