"""
Rule-based Advice Engine for Churn Guard

Provides rule-based recommendations for churn prevention based on
project type and customer data patterns.
"""

import json
import os
from typing import Dict, List, Any
from datetime import datetime


class RuleEngine:
    """
    Rule-based advice engine based on customer data patterns and project type.
    
    Provides immediate, actionable recommendations based on predefined rules
    that are tailored to different project types (SaaS, e-commerce, mobile apps, etc.).
    """
    
    def __init__(self, project_type: str = "generic"):
        """
        Initialize rule engine.
        
        Args:
            project_type: Type of project (saas, ecommerce, mobile_app, telecom, generic)
        """
        self.project_type = project_type.lower()
        self.rules = self._load_rules()
    
    def _load_rules(self) -> Dict[str, List[Dict]]:
        """Load rules for the project type."""
        rules_file = f"advice/rules_{self.project_type}.json"
        
        if os.path.exists(rules_file):
            try:
                with open(rules_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Could not load rules file: {e}")
        
        # Return default rules if file doesn't exist
        return self._get_default_rules()
    
    def _get_default_rules(self) -> Dict[str, List[Dict]]:
        """Get default rules for the project type."""
        if self.project_type == "saas":
            return self._get_saas_rules()
        elif self.project_type == "ecommerce":
            return self._get_ecommerce_rules()
        elif self.project_type == "mobile_app":
            return self._get_mobile_app_rules()
        elif self.project_type == "telecom":
            return self._get_telecom_rules()
        else:
            return self._get_generic_rules()
    
    def _get_saas_rules(self) -> Dict[str, List[Dict]]:
        """Get SaaS-specific rules."""
        return {
            "engagement": [
                {
                    "condition": "engagement_score < 3",
                    "advice": "Increase user engagement through onboarding programs, feature tutorials, and personalized training sessions.",
                    "priority": "high",
                    "impact": "high",
                    "type": "engagement_boost"
                },
                {
                    "condition": "usage_intensity < 2",
                    "advice": "Offer advanced features and integrations to increase usage intensity and platform stickiness.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "feature_adoption"
                }
            ],
            "retention": [
                {
                    "condition": "tenure_months < 3",
                    "advice": "Implement early-stage retention program with dedicated success manager and regular check-ins.",
                    "priority": "critical",
                    "impact": "high",
                    "type": "early_retention"
                },
                {
                    "condition": "contract_type == 'Month-to-month'",
                    "advice": "Offer annual contract discounts and exclusive features to encourage longer commitments.",
                    "priority": "high",
                    "impact": "high",
                    "type": "contract_extension"
                }
            ],
            "satisfaction": [
                {
                    "condition": "satisfaction_score <= 2",
                    "advice": "Immediate customer success intervention with personalized support and feature optimization.",
                    "priority": "critical",
                    "impact": "high",
                    "type": "satisfaction_recovery"
                },
                {
                    "condition": "support_tickets >= 3",
                    "advice": "Proactive support outreach and issue resolution to prevent escalation.",
                    "priority": "high",
                    "impact": "medium",
                    "type": "support_intervention"
                }
            ]
        }
    
    def _get_ecommerce_rules(self) -> Dict[str, List[Dict]]:
        """Get e-commerce specific rules."""
        return {
            "purchase_behavior": [
                {
                    "condition": "purchases_last_month == 0",
                    "advice": "Send personalized product recommendations and exclusive offers to re-engage inactive customers.",
                    "priority": "critical",
                    "impact": "high",
                    "type": "re_engagement"
                },
                {
                    "condition": "avg_purchase_value < 50",
                    "advice": "Implement upselling strategies and bundle offers to increase average order value.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "value_increase"
                }
            ],
            "engagement": [
                {
                    "condition": "engagement_score < 5",
                    "advice": "Launch targeted email campaigns and social media engagement to increase site interaction.",
                    "priority": "high",
                    "impact": "medium",
                    "type": "engagement_boost"
                },
                {
                    "condition": "cart_abandonment_rate > 0.7",
                    "advice": "Implement cart abandonment recovery campaigns with personalized follow-ups.",
                    "priority": "high",
                    "impact": "high",
                    "type": "cart_recovery"
                }
            ],
            "loyalty": [
                {
                    "condition": "tenure_months < 6",
                    "advice": "Enroll in loyalty program with early rewards and exclusive member benefits.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "loyalty_program"
                },
                {
                    "condition": "customer_segment == 'Basic'",
                    "advice": "Offer premium membership trial with enhanced benefits to encourage upgrade.",
                    "priority": "low",
                    "impact": "low",
                    "type": "tier_upgrade"
                }
            ]
        }
    
    def _get_mobile_app_rules(self) -> Dict[str, List[Dict]]:
        """Get mobile app specific rules."""
        return {
            "usage": [
                {
                    "condition": "engagement_score < 2",
                    "advice": "Send push notifications with personalized content and gamification elements to increase app usage.",
                    "priority": "high",
                    "impact": "high",
                    "type": "usage_boost"
                },
                {
                    "condition": "session_time < 5",
                    "advice": "Improve app onboarding and introduce engaging features to increase session duration.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "session_improvement"
                }
            ],
            "monetization": [
                {
                    "condition": "purchases_last_month == 0 and subscription_status == 0",
                    "advice": "Offer limited-time promotions and freemium upgrades to encourage first purchase.",
                    "priority": "high",
                    "impact": "medium",
                    "type": "monetization"
                },
                {
                    "condition": "feature_usage < 3",
                    "advice": "Highlight key app features through in-app tutorials and feature discovery campaigns.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "feature_adoption"
                }
            ],
            "retention": [
                {
                    "condition": "tenure_months < 1",
                    "advice": "Implement new user retention program with daily engagement challenges and rewards.",
                    "priority": "critical",
                    "impact": "high",
                    "type": "early_retention"
                },
                {
                    "condition": "satisfaction_score <= 2",
                    "advice": "Gather detailed feedback and implement requested features to improve user satisfaction.",
                    "priority": "high",
                    "impact": "high",
                    "type": "satisfaction_improvement"
                }
            ]
        }
    
    def _get_telecom_rules(self) -> Dict[str, List[Dict]]:
        """Get telecom specific rules."""
        return {
            "usage": [
                {
                    "condition": "usage_intensity < 1",
                    "advice": "Offer data boost promotions and usage-based incentives to increase service utilization.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "usage_boost"
                },
                {
                    "condition": "engagement_score < 3",
                    "advice": "Provide personalized service recommendations and loyalty rewards to increase engagement.",
                    "priority": "high",
                    "impact": "medium",
                    "type": "engagement_boost"
                }
            ],
            "service": [
                {
                    "condition": "complaints >= 2",
                    "advice": "Immediate service review and proactive resolution of outstanding issues.",
                    "priority": "critical",
                    "impact": "high",
                    "type": "service_recovery"
                },
                {
                    "condition": "support_tickets >= 3",
                    "advice": "Assign dedicated account manager for personalized support and issue prevention.",
                    "priority": "high",
                    "impact": "high",
                    "type": "dedicated_support"
                }
            ],
            "contract": [
                {
                    "condition": "contract_type == 'Month-to-month'",
                    "advice": "Offer contract extension incentives with exclusive benefits and price protection.",
                    "priority": "high",
                    "impact": "high",
                    "type": "contract_extension"
                },
                {
                    "condition": "tenure_months < 6",
                    "advice": "Implement new customer retention program with special offers and priority support.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "early_retention"
                }
            ]
        }
    
    def _get_generic_rules(self) -> Dict[str, List[Dict]]:
        """Get generic rules for any project type."""
        return {
            "satisfaction": [
                {
                    "condition": "satisfaction_score <= 2",
                    "advice": "Immediate customer success intervention with personalized support and issue resolution.",
                    "priority": "critical",
                    "impact": "high",
                    "type": "satisfaction_recovery"
                },
                {
                    "condition": "complaints >= 2",
                    "advice": "Proactive outreach to address concerns and implement preventive measures.",
                    "priority": "high",
                    "impact": "high",
                    "type": "complaint_resolution"
                }
            ],
            "engagement": [
                {
                    "condition": "engagement_score < 3",
                    "advice": "Increase customer engagement through personalized communications and value-added services.",
                    "priority": "high",
                    "impact": "medium",
                    "type": "engagement_boost"
                },
                {
                    "condition": "tenure_months < 6",
                    "advice": "Implement early-stage retention program with onboarding support and regular check-ins.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "early_retention"
                }
            ],
            "value": [
                {
                    "condition": "monthly_charges > 100",
                    "advice": "Offer value-added services and premium features to justify higher costs.",
                    "priority": "medium",
                    "impact": "medium",
                    "type": "value_justification"
                },
                {
                    "condition": "payment_consistency < 0.8",
                    "advice": "Implement flexible payment options and payment assistance programs.",
                    "priority": "high",
                    "impact": "high",
                    "type": "payment_support"
                }
            ]
        }
    
    def generate_advice(self, customer_data: Dict, churn_probability: float) -> List[Dict]:
        """
        Generate rule-based advice for a customer.
        
        Args:
            customer_data: Customer data dictionary
            churn_probability: Predicted churn probability
            
        Returns:
            List of advice recommendations
        """
        advice = []
        
        # Evaluate each rule category
        for category, rules in self.rules.items():
            for rule in rules:
                if self._evaluate_condition(rule['condition'], customer_data):
                    advice_item = {
                        'category': category,
                        'advice': rule['advice'],
                        'priority': rule['priority'],
                        'impact': rule['impact'],
                        'type': rule['type'],
                        'source': 'rules',
                        'condition': rule['condition']
                    }
                    advice.append(advice_item)
        
        # Add probability-based rules
        if churn_probability >= 0.8:
            advice.append({
                'category': 'urgent',
                'advice': 'Immediate executive intervention required - customer at critical churn risk.',
                'priority': 'critical',
                'impact': 'high',
                'type': 'executive_intervention',
                'source': 'probability_threshold'
            })
        elif churn_probability >= 0.6:
            advice.append({
                'category': 'high_risk',
                'advice': 'Implement comprehensive retention strategy with multiple touchpoints.',
                'priority': 'high',
                'impact': 'high',
                'type': 'comprehensive_retention',
                'source': 'probability_threshold'
            })
        
        # Sort by priority and impact
        priority_order = {'critical': 4, 'high': 3, 'medium': 2, 'low': 1}
        impact_order = {'high': 3, 'medium': 2, 'low': 1}
        
        advice.sort(key=lambda x: (
            priority_order.get(x['priority'], 0),
            impact_order.get(x['impact'], 0)
        ), reverse=True)
        
        return advice
    
    def _evaluate_condition(self, condition: str, customer_data: Dict) -> bool:
        """
        Evaluate a rule condition against customer data.
        
        Args:
            condition: Condition string to evaluate
            customer_data: Customer data dictionary
            
        Returns:
            True if condition is met, False otherwise
        """
        try:
            # Simple condition evaluation
            # This is a basic implementation - in production, you'd want a more robust parser
            
            # Handle comparison operators
            if '>=' in condition:
                var, val = condition.split('>=')
                var = var.strip()
                val = val.strip()
                return customer_data.get(var, 0) >= float(val)
            
            elif '<=' in condition:
                var, val = condition.split('<=')
                var = var.strip()
                val = val.strip()
                return customer_data.get(var, 0) <= float(val)
            
            elif '>' in condition:
                var, val = condition.split('>')
                var = var.strip()
                val = val.strip()
                return customer_data.get(var, 0) > float(val)
            
            elif '<' in condition:
                var, val = condition.split('<')
                var = var.strip()
                val = val.strip()
                return customer_data.get(var, 0) < float(val)
            
            elif '==' in condition:
                var, val = condition.split('==')
                var = var.strip()
                val = val.strip().strip("'\"")
                return str(customer_data.get(var, '')).lower() == val.lower()
            
            elif '!=' in condition:
                var, val = condition.split('!=')
                var = var.strip()
                val = val.strip().strip("'\"")
                return str(customer_data.get(var, '')).lower() != val.lower()
            
            else:
                # Default to checking if value exists and is truthy
                return bool(customer_data.get(condition.strip(), False))
                
        except Exception as e:
            print(f"Error evaluating condition '{condition}': {e}")
            return False
    
    def add_custom_rule(self, category: str, condition: str, advice: str, 
                       priority: str = "medium", impact: str = "medium", 
                       rule_type: str = "custom"):
        """
        Add a custom rule to the engine.
        
        Args:
            category: Rule category
            condition: Condition string
            advice: Advice text
            priority: Priority level (critical, high, medium, low)
            impact: Impact level (high, medium, low)
            rule_type: Type of rule
        """
        if category not in self.rules:
            self.rules[category] = []
        
        rule = {
            "condition": condition,
            "advice": advice,
            "priority": priority,
            "impact": impact,
            "type": rule_type
        }
        
        self.rules[category].append(rule)
        self._save_rules()
    
    def _save_rules(self):
        """Save rules to file."""
        rules_file = f"advice/rules_{self.project_type}.json"
        os.makedirs(os.path.dirname(rules_file), exist_ok=True)
        
        with open(rules_file, 'w') as f:
            json.dump(self.rules, f, indent=2)
    
    def get_rule_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the rules.
        
        Returns:
            Dictionary with rule statistics
        """
        total_rules = sum(len(rules) for rules in self.rules.values())
        
        priority_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        impact_counts = {'high': 0, 'medium': 0, 'low': 0}
        
        for rules in self.rules.values():
            for rule in rules:
                priority_counts[rule.get('priority', 'medium')] += 1
                impact_counts[rule.get('impact', 'medium')] += 1
        
        return {
            'total_rules': total_rules,
            'categories': list(self.rules.keys()),
            'priority_distribution': priority_counts,
            'impact_distribution': impact_counts,
            'project_type': self.project_type
        }
