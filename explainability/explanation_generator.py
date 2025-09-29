"""
Explanation Generator for Churn Guard

Combines SHAP and LIME explanations to provide comprehensive,
human-readable explanations for churn predictions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import json
import warnings

from .shap_explainer import SHAPExplainer
from .lime_explainer import LIMEExplainer


class ExplanationGenerator:
    """
    Comprehensive explanation generator combining SHAP and LIME.
    
    Provides unified explanations that combine the strengths of both
    SHAP (global consistency) and LIME (local interpretability).
    """
    
    def __init__(self, model, feature_names: List[str], training_data: np.ndarray, 
                 project_type: str = "generic"):
        """
        Initialize explanation generator.
        
        Args:
            model: Trained churn prediction model
            feature_names: List of feature names
            training_data: Training data for explainers
            project_type: Type of project for context
        """
        self.model = model
        self.feature_names = feature_names
        self.training_data = training_data
        self.project_type = project_type.lower()
        
        # Initialize explainers
        self.shap_explainer = SHAPExplainer(model, feature_names, project_type)
        self.lime_explainer = LIMEExplainer(model, feature_names, training_data, project_type)
        
        # Explanation templates for different project types
        self.templates = self._load_explanation_templates()
    
    def _load_explanation_templates(self) -> Dict[str, Dict[str, str]]:
        """Load explanation templates for different project types."""
        return {
            "saas": {
                "high_risk": "This customer shows high churn risk due to low engagement and usage patterns. Key concerns include {risk_factors}.",
                "medium_risk": "This customer has moderate churn risk with some concerning patterns. Primary issues: {risk_factors}.",
                "low_risk": "This customer shows low churn risk with positive engagement indicators. Strengths include {protective_factors}.",
                "engagement_issue": "Low engagement score suggests the customer is not fully utilizing the platform features.",
                "usage_issue": "Low usage intensity indicates the customer may not be getting value from the service.",
                "satisfaction_issue": "Low satisfaction score indicates the customer is not happy with the service quality.",
                "retention_issue": "Short tenure combined with low engagement suggests early-stage retention problems."
            },
            "ecommerce": {
                "high_risk": "This customer shows high churn risk due to purchase behavior and engagement patterns. Key concerns: {risk_factors}.",
                "medium_risk": "This customer has moderate churn risk with some concerning purchase patterns. Issues: {risk_factors}.",
                "low_risk": "This customer shows low churn risk with positive purchase behavior. Strengths: {protective_factors}.",
                "purchase_issue": "Low purchase frequency suggests the customer is not actively shopping.",
                "value_issue": "Low average order value indicates the customer may not be finding valuable products.",
                "engagement_issue": "Low site engagement suggests the customer is not finding the shopping experience appealing.",
                "cart_issue": "High cart abandonment rate indicates friction in the checkout process."
            },
            "mobile_app": {
                "high_risk": "This user shows high churn risk due to app usage patterns. Key concerns: {risk_factors}.",
                "medium_risk": "This user has moderate churn risk with some concerning usage patterns. Issues: {risk_factors}.",
                "low_risk": "This user shows low churn risk with positive engagement. Strengths: {protective_factors}.",
                "usage_issue": "Low session frequency suggests the user is not actively using the app.",
                "session_issue": "Short session duration indicates the user is not engaged with the app content.",
                "feature_issue": "Low feature adoption suggests the user is not discovering app capabilities.",
                "monetization_issue": "No purchases or subscriptions indicate the user is not finding value in premium features."
            },
            "telecom": {
                "high_risk": "This customer shows high churn risk due to service usage and satisfaction issues. Key concerns: {risk_factors}.",
                "medium_risk": "This customer has moderate churn risk with some service concerns. Issues: {risk_factors}.",
                "low_risk": "This customer shows low churn risk with positive service usage. Strengths: {protective_factors}.",
                "usage_issue": "Low service usage suggests the customer is not getting value from their plan.",
                "service_issue": "Multiple service issues indicate problems with network quality or customer support.",
                "billing_issue": "High monthly charges without corresponding usage suggests billing dissatisfaction.",
                "support_issue": "Multiple support tickets indicate ongoing service problems."
            },
            "generic": {
                "high_risk": "This customer shows high churn risk due to multiple concerning factors. Key issues: {risk_factors}.",
                "medium_risk": "This customer has moderate churn risk with some concerning patterns. Issues: {risk_factors}.",
                "low_risk": "This customer shows low churn risk with positive indicators. Strengths: {protective_factors}.",
                "satisfaction_issue": "Low satisfaction score indicates the customer is not happy with the service.",
                "engagement_issue": "Low engagement suggests the customer is not actively using the service.",
                "support_issue": "Multiple support tickets indicate ongoing problems.",
                "value_issue": "High costs without corresponding value perception."
            }
        }
    
    def generate_comprehensive_explanation(self, customer_data: Dict, churn_probability: float) -> Dict[str, Any]:
        """
        Generate comprehensive explanation combining SHAP and LIME.
        
        Args:
            customer_data: Customer data dictionary
            churn_probability: Predicted churn probability
            
        Returns:
            Dictionary with comprehensive explanation
        """
        try:
            # Get SHAP explanation
            shap_explanation = self.shap_explainer.explain_prediction(customer_data)
            
            # Get LIME explanation
            lime_explanation = self.lime_explainer.explain_prediction(customer_data)
            
            # Combine explanations
            combined_explanation = self._combine_explanations(
                shap_explanation, lime_explanation, customer_data, churn_probability
            )
            
            return combined_explanation
            
        except Exception as e:
            return {"error": f"Could not generate explanation: {str(e)}"}
    
    def _combine_explanations(self, shap_explanation: Dict, lime_explanation: Dict, 
                            customer_data: Dict, churn_probability: float) -> Dict[str, Any]:
        """
        Combine SHAP and LIME explanations.
        
        Args:
            shap_explanation: SHAP explanation dictionary
            lime_explanation: LIME explanation dictionary
            customer_data: Customer data dictionary
            churn_probability: Churn probability
            
        Returns:
            Combined explanation dictionary
        """
        # Determine risk level
        risk_level = self._determine_risk_level(churn_probability)
        
        # Get top risk factors from both explanations
        risk_factors = self._combine_risk_factors(shap_explanation, lime_explanation)
        
        # Get protective factors
        protective_factors = self._combine_protective_factors(shap_explanation, lime_explanation)
        
        # Generate explanation text
        explanation_text = self._generate_explanation_text(
            risk_level, risk_factors, protective_factors, customer_data
        )
        
        # Get actionable insights
        actionable_insights = self._generate_actionable_insights(
            risk_factors, protective_factors, customer_data
        )
        
        # Calculate confidence
        confidence = self._calculate_combined_confidence(shap_explanation, lime_explanation)
        
        return {
            "risk_level": risk_level,
            "churn_probability": churn_probability,
            "risk_factors": risk_factors,
            "protective_factors": protective_factors,
            "explanation_text": explanation_text,
            "actionable_insights": actionable_insights,
            "confidence": confidence,
            "shap_explanation": shap_explanation,
            "lime_explanation": lime_explanation,
            "project_type": self.project_type,
            "timestamp": datetime.now().isoformat()
        }
    
    def _determine_risk_level(self, churn_probability: float) -> str:
        """Determine risk level based on churn probability."""
        if churn_probability >= 0.8:
            return "critical"
        elif churn_probability >= 0.6:
            return "high"
        elif churn_probability >= 0.4:
            return "medium"
        else:
            return "low"
    
    def _combine_risk_factors(self, shap_explanation: Dict, lime_explanation: Dict) -> List[Dict[str, Any]]:
        """Combine risk factors from both explanations."""
        risk_factors = []
        
        # Get SHAP risk factors
        if "risk_factors" in shap_explanation:
            for factor in shap_explanation["risk_factors"]:
                risk_factors.append({
                    **factor,
                    "source": "shap",
                    "combined_score": factor.get("shap_value", 0)
                })
        
        # Get LIME risk factors
        if "risk_factors" in lime_explanation:
            for factor in lime_explanation["risk_factors"]:
                risk_factors.append({
                    **factor,
                    "source": "lime",
                    "combined_score": factor.get("importance", 0)
                })
        
        # Remove duplicates and combine scores
        unique_factors = {}
        for factor in risk_factors:
            feature = factor["feature"]
            if feature in unique_factors:
                # Combine scores from both sources
                unique_factors[feature]["combined_score"] = (
                    unique_factors[feature]["combined_score"] + factor["combined_score"]
                ) / 2
                unique_factors[feature]["sources"] = unique_factors[feature].get("sources", []) + [factor["source"]]
            else:
                unique_factors[feature] = factor
                unique_factors[feature]["sources"] = [factor["source"]]
        
        # Sort by combined score
        combined_factors = list(unique_factors.values())
        combined_factors.sort(key=lambda x: abs(x["combined_score"]), reverse=True)
        
        return combined_factors[:5]  # Top 5 risk factors
    
    def _combine_protective_factors(self, shap_explanation: Dict, lime_explanation: Dict) -> List[Dict[str, Any]]:
        """Combine protective factors from both explanations."""
        protective_factors = []
        
        # Get SHAP protective factors
        if "protective_factors" in shap_explanation:
            for factor in shap_explanation["protective_factors"]:
                protective_factors.append({
                    **factor,
                    "source": "shap",
                    "combined_score": factor.get("shap_value", 0)
                })
        
        # Get LIME protective factors
        if "protective_factors" in lime_explanation:
            for factor in lime_explanation["protective_factors"]:
                protective_factors.append({
                    **factor,
                    "source": "lime",
                    "combined_score": factor.get("importance", 0)
                })
        
        # Remove duplicates and combine scores
        unique_factors = {}
        for factor in protective_factors:
            feature = factor["feature"]
            if feature in unique_factors:
                # Combine scores from both sources
                unique_factors[feature]["combined_score"] = (
                    unique_factors[feature]["combined_score"] + factor["combined_score"]
                ) / 2
                unique_factors[feature]["sources"] = unique_factors[feature].get("sources", []) + [factor["source"]]
            else:
                unique_factors[feature] = factor
                unique_factors[feature]["sources"] = [factor["source"]]
        
        # Sort by combined score
        combined_factors = list(unique_factors.values())
        combined_factors.sort(key=lambda x: abs(x["combined_score"]), reverse=True)
        
        return combined_factors[:5]  # Top 5 protective factors
    
    def _generate_explanation_text(self, risk_level: str, risk_factors: List[Dict], 
                                 protective_factors: List[Dict], customer_data: Dict) -> str:
        """Generate human-readable explanation text."""
        templates = self.templates.get(self.project_type, self.templates["generic"])
        
        # Get risk factor names
        risk_factor_names = [factor["feature"] for factor in risk_factors[:3]]
        protective_factor_names = [factor["feature"] for factor in protective_factors[:3]]
        
        # Generate base explanation
        if risk_level in ["critical", "high"]:
            template = templates["high_risk"]
        elif risk_level == "medium":
            template = templates["medium_risk"]
        else:
            template = templates["low_risk"]
        
        explanation = template.format(
            risk_factors=", ".join(risk_factor_names),
            protective_factors=", ".join(protective_factor_names)
        )
        
        # Add specific insights based on project type
        specific_insights = self._get_specific_insights(customer_data, risk_factors)
        if specific_insights:
            explanation += " " + specific_insights
        
        return explanation
    
    def _get_specific_insights(self, customer_data: Dict, risk_factors: List[Dict]) -> str:
        """Get specific insights based on customer data and risk factors."""
        insights = []
        templates = self.templates.get(self.project_type, self.templates["generic"])
        
        # Check for specific issues
        if any(factor["feature"] == "satisfaction_score" for factor in risk_factors):
            if customer_data.get("satisfaction_score", 3) <= 2:
                insights.append(templates.get("satisfaction_issue", "Low satisfaction score indicates service issues."))
        
        if any(factor["feature"] == "engagement_score" for factor in risk_factors):
            if customer_data.get("engagement_score", 0) < 3:
                insights.append(templates.get("engagement_issue", "Low engagement suggests limited usage."))
        
        if any(factor["feature"] == "complaints" for factor in risk_factors):
            if customer_data.get("complaints", 0) >= 2:
                insights.append(templates.get("support_issue", "Multiple complaints indicate ongoing problems."))
        
        # Project-specific insights
        if self.project_type == "saas":
            if any(factor["feature"] == "usage_intensity" for factor in risk_factors):
                insights.append(templates.get("usage_issue", "Low usage intensity suggests limited platform value."))
        
        elif self.project_type == "ecommerce":
            if any(factor["feature"] == "purchases_last_month" for factor in risk_factors):
                insights.append(templates.get("purchase_issue", "Low purchase frequency suggests limited shopping activity."))
        
        elif self.project_type == "mobile_app":
            if any(factor["feature"] == "session_time" for factor in risk_factors):
                insights.append(templates.get("session_issue", "Short session duration indicates limited app engagement."))
        
        elif self.project_type == "telecom":
            if any(factor["feature"] == "usage_intensity" for factor in risk_factors):
                insights.append(templates.get("usage_issue", "Low service usage suggests limited plan value."))
        
        return " ".join(insights)
    
    def _generate_actionable_insights(self, risk_factors: List[Dict], protective_factors: List[Dict], 
                                    customer_data: Dict) -> List[Dict[str, str]]:
        """Generate actionable insights based on risk and protective factors."""
        insights = []
        
        # Generate insights based on risk factors
        for factor in risk_factors[:3]:
            feature = factor["feature"]
            insight = self._get_actionable_insight(feature, factor["combined_score"], "risk")
            if insight:
                insights.append(insight)
        
        # Generate insights based on protective factors
        for factor in protective_factors[:3]:
            feature = factor["feature"]
            insight = self._get_actionable_insight(feature, factor["combined_score"], "protective")
            if insight:
                insights.append(insight)
        
        return insights
    
    def _get_actionable_insight(self, feature: str, score: float, factor_type: str) -> Dict[str, str]:
        """Get actionable insight for a specific feature."""
        insights = {
            "satisfaction_score": {
                "risk": "Implement immediate customer satisfaction improvement measures with dedicated support.",
                "protective": "Maintain high satisfaction through continued excellent service delivery."
            },
            "complaints": {
                "risk": "Address outstanding complaints immediately and implement preventive measures.",
                "protective": "Continue proactive complaint prevention and resolution processes."
            },
            "support_tickets": {
                "risk": "Provide proactive support intervention to resolve issues before escalation.",
                "protective": "Maintain current support quality to prevent future issues."
            },
            "engagement_score": {
                "risk": "Increase customer engagement through personalized interactions and value-added services.",
                "protective": "Continue current engagement strategies that are working well."
            },
            "tenure_months": {
                "risk": "Implement early-stage retention program with onboarding support.",
                "protective": "Leverage long-term relationship for upselling and cross-selling opportunities."
            },
            "monthly_charges": {
                "risk": "Review pricing strategy and offer value-added services to justify costs.",
                "protective": "Continue providing value that justifies the current pricing level."
            }
        }
        
        if feature in insights and factor_type in insights[feature]:
            return {
                "feature": feature,
                "insight": insights[feature][factor_type],
                "priority": "high" if abs(score) > 0.1 else "medium"
            }
        
        return None
    
    def _calculate_combined_confidence(self, shap_explanation: Dict, lime_explanation: Dict) -> float:
        """Calculate combined confidence from both explanations."""
        shap_confidence = shap_explanation.get("confidence", 0.5)
        lime_confidence = lime_explanation.get("confidence", 0.5)
        
        # Weighted average with slight preference for SHAP (global consistency)
        combined_confidence = (shap_confidence * 0.6) + (lime_confidence * 0.4)
        
        return min(combined_confidence, 1.0)
    
    def export_explanation(self, explanation: Dict[str, Any], filepath: str):
        """Export explanation to file."""
        with open(filepath, 'w') as f:
            json.dump(explanation, f, indent=2)
    
    def get_explanation_summary(self, customer_data: Dict, churn_probability: float) -> Dict[str, Any]:
        """Get a summary of the explanation for a customer."""
        explanation = self.generate_comprehensive_explanation(customer_data, churn_probability)
        
        if "error" in explanation:
            return explanation
        
        return {
            "risk_level": explanation["risk_level"],
            "churn_probability": explanation["churn_probability"],
            "primary_concerns": [rf["feature"] for rf in explanation["risk_factors"][:3]],
            "strengths": [pf["feature"] for pf in explanation["protective_factors"][:3]],
            "explanation": explanation["explanation_text"],
            "confidence": explanation["confidence"],
            "actionable_insights": explanation["actionable_insights"]
        }
