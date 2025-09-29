#!/usr/bin/env python3
"""
Advice Engine for generating project-specific recommendations.
Combines rules, SHAP explanations, and market intelligence.
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdviceEngine:
    """Engine for generating personalized advice based on context and data."""
    
    def __init__(self, rules_path: str = "advice/rules.json"):
        """Initialize advice engine with rules."""
        self.rules_path = rules_path
        self.rules = self._load_rules()
        
    def _load_rules(self) -> Dict[str, Any]:
        """Load advice rules from JSON file."""
        try:
            with open(self.rules_path, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.error(f"Error loading rules: {e}")
            return self._get_default_rules()
    
    def _get_default_rules(self) -> Dict[str, Any]:
        """Get default rules if file not found."""
        return {
            "domain_rules": {},
            "general_rules": {
                "high_churn_risk": {
                    "condition": "churn_probability > 0.7",
                    "priority": "critical",
                    "actions": ["Contact customer immediately", "Offer retention incentives"]
                }
            }
        }
    
    def _evaluate_condition(self, condition: str, sample: Dict[str, Any]) -> bool:
        """
        Evaluate a condition string against sample data.
        
        Args:
            condition: Condition string (e.g., "churn_probability > 0.7")
            sample: Sample data dictionary
            
        Returns:
            bool: Whether condition is met
        """
        try:
            # Simple condition evaluation
            # Replace variable names with values
            eval_condition = condition
            for key, value in sample.items():
                if isinstance(value, (int, float)):
                    eval_condition = eval_condition.replace(key, str(value))
            
            # Evaluate the condition
            return eval(eval_condition)
        except Exception as e:
            logger.warning(f"Error evaluating condition '{condition}': {e}")
            return False
    
    def _get_domain_rules(self, domain: str) -> Dict[str, Any]:
        """Get domain-specific rules."""
        domain_rules = self.rules.get("domain_rules", {})
        return domain_rules.get(domain, {})
    
    def _get_general_rules(self) -> Dict[str, Any]:
        """Get general rules."""
        return self.rules.get("general_rules", {})
    
    def _get_market_intel_rules(self) -> Dict[str, Any]:
        """Get market intelligence rules."""
        return self.rules.get("market_intel_rules", {})
    
    def _prioritize_actions(self, actions: List[str], priority: str) -> List[str]:
        """Prioritize actions based on priority level."""
        priority_weights = {
            "critical": 4,
            "high": 3,
            "medium": 2,
            "low": 1
        }
        
        weight = priority_weights.get(priority, 1)
        return actions[:weight * 2]  # Limit actions based on priority
    
    def _generate_shap_based_advice(self, shap_values: Dict[str, float], 
                                  sample: Dict[str, Any]) -> List[str]:
        """Generate advice based on SHAP values."""
        advice = []
        
        # Sort features by SHAP importance
        sorted_features = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
        
        for feature, importance in sorted_features[:3]:  # Top 3 features
            if importance > 0.1:  # Positive impact
                advice.append(f"Leverage {feature} to improve retention (impact: {importance:.3f})")
            elif importance < -0.1:  # Negative impact
                advice.append(f"Address {feature} to reduce churn risk (impact: {importance:.3f})")
        
        return advice
    
    def generate_advice(self, sample: Dict[str, Any], context: Dict[str, Any], 
                       market_intel: Optional[Dict[str, Any]] = None,
                       shap_values: Optional[Dict[str, float]] = None) -> List[str]:
        """
        Generate personalized advice for a customer sample.
        
        Args:
            sample: Customer data sample
            context: Project context
            market_intel: Market intelligence data
            shap_values: SHAP feature importance values
            
        Returns:
            List[str]: Personalized advice recommendations
        """
        logger.info("Generating personalized advice...")
        
        advice = []
        domain = context.get("domain", "SaaS")
        
        # Get domain-specific rules
        domain_rules = self._get_domain_rules(domain)
        
        # Evaluate domain-specific triggers
        for trigger_name, trigger_data in domain_rules.get("triggers", {}).items():
            condition = trigger_data.get("condition", "")
            priority = trigger_data.get("priority", "medium")
            actions = trigger_data.get("actions", [])
            
            if self._evaluate_condition(condition, sample):
                prioritized_actions = self._prioritize_actions(actions, priority)
                advice.extend(prioritized_actions)
                logger.info(f"Trigger '{trigger_name}' activated with {len(prioritized_actions)} actions")
        
        # Evaluate general rules
        general_rules = self._get_general_rules()
        for rule_name, rule_data in general_rules.items():
            condition = rule_data.get("condition", "")
            priority = rule_data.get("priority", "medium")
            actions = rule_data.get("actions", [])
            
            if self._evaluate_condition(condition, sample):
                prioritized_actions = self._prioritize_actions(actions, priority)
                advice.extend(prioritized_actions)
                logger.info(f"General rule '{rule_name}' activated with {len(prioritized_actions)} actions")
        
        # Evaluate market intelligence rules
        if market_intel:
            market_rules = self._get_market_intel_rules()
            for rule_name, rule_data in market_rules.items():
                condition = rule_data.get("condition", "")
                priority = rule_data.get("priority", "medium")
                actions = rule_data.get("actions", [])
                
                if self._evaluate_condition(condition, sample):
                    prioritized_actions = self._prioritize_actions(actions, priority)
                    advice.extend(prioritized_actions)
                    logger.info(f"Market rule '{rule_name}' activated with {len(prioritized_actions)} actions")
        
        # Add SHAP-based advice if available
        if shap_values:
            shap_advice = self._generate_shap_based_advice(shap_values, sample)
            advice.extend(shap_advice)
        
        # Remove duplicates while preserving order
        unique_advice = []
        seen = set()
        for item in advice:
            if item not in seen:
                seen.add(item)
                unique_advice.append(item)
        
        # Limit to top 10 recommendations
        final_advice = unique_advice[:10]
        
        logger.info(f"Generated {len(final_advice)} personalized recommendations")
        return final_advice
    
    def generate_bulk_advice(self, samples: List[Dict[str, Any]], context: Dict[str, Any],
                           market_intel: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Generate advice for multiple samples.
        
        Args:
            samples: List of customer data samples
            context: Project context
            market_intel: Market intelligence data
            
        Returns:
            List[Dict]: Advice for each sample
        """
        logger.info(f"Generating bulk advice for {len(samples)} samples...")
        
        results = []
        for i, sample in enumerate(samples):
            advice = self.generate_advice(sample, context, market_intel)
            results.append({
                "sample_id": i,
                "sample": sample,
                "advice": advice,
                "advice_count": len(advice)
            })
        
        logger.info(f"Bulk advice generation completed for {len(results)} samples")
        return results
    
    def get_advice_summary(self, advice_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary of advice results."""
        total_advice = sum(result["advice_count"] for result in advice_results)
        
        # Count advice by type
        advice_types = {}
        for result in advice_results:
            for advice in result["advice"]:
                # Simple categorization
                if "contact" in advice.lower() or "call" in advice.lower():
                    advice_types["outreach"] = advice_types.get("outreach", 0) + 1
                elif "discount" in advice.lower() or "incentive" in advice.lower():
                    advice_types["incentives"] = advice_types.get("incentives", 0) + 1
                elif "support" in advice.lower() or "help" in advice.lower():
                    advice_types["support"] = advice_types.get("support", 0) + 1
                else:
                    advice_types["other"] = advice_types.get("other", 0) + 1
        
        return {
            "total_samples": len(advice_results),
            "total_advice": total_advice,
            "avg_advice_per_sample": total_advice / len(advice_results) if advice_results else 0,
            "advice_types": advice_types,
            "generated_at": datetime.now().isoformat()
        }

def generate_advice(sample: Dict[str, Any], context: Dict[str, Any], 
                   market_intel: Optional[Dict[str, Any]] = None,
                   shap_values: Optional[Dict[str, float]] = None) -> List[str]:
    """
    Convenience function for generating advice.
    
    Args:
        sample: Customer data sample
        context: Project context
        market_intel: Market intelligence data
        shap_values: SHAP feature importance values
        
    Returns:
        List[str]: Personalized advice recommendations
    """
    engine = AdviceEngine()
    return engine.generate_advice(sample, context, market_intel, shap_values)

if __name__ == "__main__":
    # Test the advice engine
    test_sample = {
        "churn_probability": 0.75,
        "usage_intensity_score": 0.2,
        "support_tickets": 5,
        "tenure_months": 3,
        "satisfaction_score": 2
    }
    
    test_context = {
        "domain": "SaaS",
        "pricing_model": "subscription"
    }
    
    test_market_intel = {
        "pricing_insights": {
            "price_band": "medium"
        }
    }
    
    test_shap_values = {
        "usage_intensity_score": -0.3,
        "support_tickets": 0.2,
        "satisfaction_score": -0.4
    }
    
    advice = generate_advice(test_sample, test_context, test_market_intel, test_shap_values)
    print("Generated Advice:")
    for i, item in enumerate(advice, 1):
        print(f"{i}. {item}")
