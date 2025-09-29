"""
Hybrid Advice Engine for Churn Guard

Combines rule-based recommendations with ML-based learning to provide
tailored churn prevention advice based on project type and historical data.
"""

import json
import os
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import pandas as pd
import numpy as np
from .rule_engine import RuleEngine
from .ml_advisor import MLAdvisor


class ProjectType:
    """Project types supported by the advice engine."""
    SAAS = "saas"
    ECOMMERCE = "ecommerce"
    MOBILE_APP = "mobile_app"
    TELECOM = "telecom"
    GENERIC = "generic"


class AdviceEngine:
    """
    Hybrid advice engine combining rules and ML for churn prevention.
    
    Provides project-specific recommendations based on customer data,
    historical success patterns, and learned effectiveness of actions.
    """
    
    def __init__(self, project_type: str = "generic", data_dir: str = "advice/data"):
        """
        Initialize advice engine.
        
        Args:
            project_type: Type of project (saas, ecommerce, mobile_app, telecom, generic)
            data_dir: Directory to store advice data and models
        """
        self.project_type = project_type.lower()
        self.data_dir = data_dir
        self.rule_engine = RuleEngine(project_type)
        self.ml_advisor = MLAdvisor(project_type, data_dir)
        
        # Ensure data directory exists
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(f"{data_dir}/models", exist_ok=True)
        os.makedirs(f"{data_dir}/history", exist_ok=True)
        
        # Load or initialize advice history
        self.advice_history = self._load_advice_history()
    
    def _load_advice_history(self) -> List[Dict]:
        """Load historical advice data."""
        history_file = f"{self.data_dir}/history/advice_history.json"
        if os.path.exists(history_file):
            try:
                with open(history_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Could not load advice history: {e}")
        return []
    
    def _save_advice_history(self):
        """Save advice history to file."""
        history_file = f"{self.data_dir}/history/advice_history.json"
        with open(history_file, 'w') as f:
            json.dump(self.advice_history, f, indent=2)
    
    def generate_advice(self, customer_data: Dict, churn_probability: float) -> Dict[str, Any]:
        """
        Generate comprehensive advice for a customer.
        
        Args:
            customer_data: Customer data dictionary
            churn_probability: Predicted churn probability (0-1)
            
        Returns:
            Dictionary containing advice, explanations, and metadata
        """
        # Get rule-based advice
        rule_advice = self.rule_engine.generate_advice(customer_data, churn_probability)
        
        # Get ML-based advice
        ml_advice = self.ml_advisor.generate_advice(customer_data, churn_probability)
        
        # Combine and prioritize advice
        combined_advice = self._combine_advice(rule_advice, ml_advice, churn_probability)
        
        # Add project-specific context
        context = self._get_project_context(customer_data)
        
        # Generate explanation
        explanation = self._generate_explanation(customer_data, churn_probability)
        
        return {
            'advice': combined_advice,
            'explanation': explanation,
            'context': context,
            'churn_probability': churn_probability,
            'risk_level': self._assess_risk_level(churn_probability),
            'project_type': self.project_type,
            'timestamp': datetime.now().isoformat()
        }
    
    def _combine_advice(self, rule_advice: List[Dict], ml_advice: List[Dict], 
                       churn_probability: float) -> List[Dict]:
        """
        Combine rule-based and ML-based advice.
        
        Args:
            rule_advice: Rule-based recommendations
            ml_advice: ML-based recommendations
            churn_probability: Churn probability for weighting
            
        Returns:
            Combined and prioritized advice list
        """
        combined = []
        
        # Add high-priority rule-based advice
        for advice in rule_advice:
            if advice.get('priority', 'medium') in ['high', 'critical']:
                combined.append({
                    **advice,
                    'source': 'rules',
                    'confidence': 0.9
                })
        
        # Add ML-based advice with confidence weighting
        for advice in ml_advice:
            confidence = advice.get('confidence', 0.7)
            # Weight by churn probability
            weighted_confidence = confidence * (0.5 + churn_probability * 0.5)
            
            combined.append({
                **advice,
                'source': 'ml',
                'confidence': weighted_confidence
            })
        
        # Add medium-priority rule-based advice
        for advice in rule_advice:
            if advice.get('priority', 'medium') == 'medium':
                combined.append({
                    **advice,
                    'source': 'rules',
                    'confidence': 0.7
                })
        
        # Sort by confidence and priority
        combined.sort(key=lambda x: (
            x.get('priority', 'medium') == 'critical',
            x.get('confidence', 0),
            x.get('impact', 0)
        ), reverse=True)
        
        # Return top 5 recommendations
        return combined[:5]
    
    def _get_project_context(self, customer_data: Dict) -> Dict[str, Any]:
        """
        Get project-specific context for the customer.
        
        Args:
            customer_data: Customer data dictionary
            
        Returns:
            Context dictionary
        """
        context = {
            'project_type': self.project_type,
            'customer_segment': customer_data.get('customer_segment', 'Basic'),
            'tenure_months': customer_data.get('tenure_months', 0),
            'engagement_level': self._assess_engagement_level(customer_data),
            'value_tier': self._assess_value_tier(customer_data)
        }
        
        # Add project-specific context
        if self.project_type == "saas":
            context.update({
                'usage_intensity': customer_data.get('usage_intensity', 0),
                'feature_adoption': customer_data.get('feature_usage', 0),
                'plan_type': customer_data.get('customer_segment', 'Basic')
            })
        elif self.project_type == "ecommerce":
            context.update({
                'purchase_frequency': customer_data.get('purchases_last_month', 0),
                'avg_order_value': customer_data.get('avg_purchase_value', 0),
                'cart_abandonment': customer_data.get('cart_abandonment_rate', 0.3)
            })
        elif self.project_type == "mobile_app":
            context.update({
                'session_frequency': customer_data.get('engagement_score', 0),
                'feature_usage': customer_data.get('feature_usage', 0),
                'subscription_status': customer_data.get('subscription_status', 0)
            })
        elif self.project_type == "telecom":
            context.update({
                'usage_intensity': customer_data.get('usage_intensity', 0),
                'service_issues': customer_data.get('service_issues', 0),
                'plan_type': customer_data.get('customer_segment', 'Basic')
            })
        
        return context
    
    def _assess_engagement_level(self, customer_data: Dict) -> str:
        """Assess customer engagement level."""
        engagement_score = customer_data.get('engagement_score', 0)
        
        if engagement_score >= 8:
            return "high"
        elif engagement_score >= 4:
            return "medium"
        else:
            return "low"
    
    def _assess_value_tier(self, customer_data: Dict) -> str:
        """Assess customer value tier."""
        monthly_charges = customer_data.get('monthly_charges', 0)
        total_charges = customer_data.get('total_charges', 0)
        
        if monthly_charges >= 100 or total_charges >= 1000:
            return "high"
        elif monthly_charges >= 50 or total_charges >= 500:
            return "medium"
        else:
            return "low"
    
    def _assess_risk_level(self, churn_probability: float) -> str:
        """Assess churn risk level."""
        if churn_probability >= 0.8:
            return "critical"
        elif churn_probability >= 0.6:
            return "high"
        elif churn_probability >= 0.4:
            return "medium"
        else:
            return "low"
    
    def _generate_explanation(self, customer_data: Dict, churn_probability: float) -> Dict[str, Any]:
        """
        Generate explanation for the churn prediction.
        
        Args:
            customer_data: Customer data dictionary
            churn_probability: Churn probability
            
        Returns:
            Explanation dictionary
        """
        risk_factors = []
        positive_factors = []
        
        # Analyze risk factors
        if customer_data.get('satisfaction_score', 3) <= 2:
            risk_factors.append("Low satisfaction score")
        
        if customer_data.get('complaints', 0) >= 2:
            risk_factors.append("Multiple complaints")
        
        if customer_data.get('support_tickets', 0) >= 3:
            risk_factors.append("High support ticket volume")
        
        if customer_data.get('tenure_months', 0) < 6:
            risk_factors.append("Short tenure")
        
        if customer_data.get('engagement_score', 0) < 3:
            risk_factors.append("Low engagement")
        
        if customer_data.get('contract_type') == 'Month-to-month':
            risk_factors.append("Month-to-month contract")
        
        # Analyze positive factors
        if customer_data.get('satisfaction_score', 3) >= 4:
            positive_factors.append("High satisfaction")
        
        if customer_data.get('tenure_months', 0) >= 24:
            positive_factors.append("Long tenure")
        
        if customer_data.get('engagement_score', 0) >= 7:
            positive_factors.append("High engagement")
        
        if customer_data.get('contract_type') in ['One year', 'Two year']:
            positive_factors.append("Long-term contract")
        
        return {
            'risk_factors': risk_factors,
            'positive_factors': positive_factors,
            'primary_concerns': risk_factors[:3],
            'strengths': positive_factors[:3]
        }
    
    def record_advice_outcome(self, customer_id: str, advice_given: List[Dict], 
                           outcome: str, churn_occurred: bool, 
                           follow_up_date: Optional[str] = None):
        """
        Record the outcome of given advice for learning.
        
        Args:
            customer_id: Customer identifier
            advice_given: List of advice given
            outcome: Outcome description
            churn_occurred: Whether customer churned
            follow_up_date: Follow-up date if applicable
        """
        record = {
            'customer_id': customer_id,
            'advice_given': advice_given,
            'outcome': outcome,
            'churn_occurred': churn_occurred,
            'follow_up_date': follow_up_date,
            'timestamp': datetime.now().isoformat(),
            'project_type': self.project_type
        }
        
        self.advice_history.append(record)
        self._save_advice_history()
        
        # Update ML advisor with new data
        self.ml_advisor.update_model(record)
    
    def get_advice_effectiveness(self) -> Dict[str, Any]:
        """
        Get effectiveness statistics for different advice types.
        
        Returns:
            Dictionary with effectiveness metrics
        """
        if not self.advice_history:
            return {"message": "No advice history available"}
        
        # Analyze advice effectiveness
        total_advice = len(self.advice_history)
        successful_advice = sum(1 for record in self.advice_history 
                              if not record.get('churn_occurred', True))
        
        effectiveness_rate = successful_advice / total_advice if total_advice > 0 else 0
        
        # Analyze by advice type
        advice_types = {}
        for record in self.advice_history:
            for advice in record.get('advice_given', []):
                advice_type = advice.get('type', 'unknown')
                if advice_type not in advice_types:
                    advice_types[advice_type] = {'total': 0, 'successful': 0}
                
                advice_types[advice_type]['total'] += 1
                if not record.get('churn_occurred', True):
                    advice_types[advice_type]['successful'] += 1
        
        # Calculate effectiveness by type
        type_effectiveness = {}
        for advice_type, stats in advice_types.items():
            type_effectiveness[advice_type] = {
                'total_given': stats['total'],
                'successful': stats['successful'],
                'effectiveness_rate': stats['successful'] / stats['total'] if stats['total'] > 0 else 0
            }
        
        return {
            'total_advice_given': total_advice,
            'overall_effectiveness': effectiveness_rate,
            'by_advice_type': type_effectiveness,
            'project_type': self.project_type
        }
    
    def export_advice_data(self, filepath: str):
        """
        Export advice history to file.
        
        Args:
            filepath: Path to export file
        """
        with open(filepath, 'w') as f:
            json.dump(self.advice_history, f, indent=2)
    
    def import_advice_data(self, filepath: str):
        """
        Import advice history from file.
        
        Args:
            filepath: Path to import file
        """
        try:
            with open(filepath, 'r') as f:
                imported_data = json.load(f)
            
            self.advice_history.extend(imported_data)
            self._save_advice_history()
            
            # Retrain ML advisor with imported data
            for record in imported_data:
                self.ml_advisor.update_model(record)
                
        except Exception as e:
            print(f"Error importing advice data: {e}")
