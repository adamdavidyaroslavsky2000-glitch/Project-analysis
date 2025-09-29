"""
LIME Explainer for Churn Guard

Provides LIME-based explanations for churn predictions, offering
local interpretable model-agnostic explanations.
"""

import numpy as np
import pandas as pd
import lime
import lime.lime_tabular
from typing import Dict, List, Any, Optional, Tuple
import warnings
import json
from datetime import datetime


class LIMEExplainer:
    """
    LIME-based explainer for churn prediction models.
    
    Provides local explanations for individual predictions using
    LIME (Local Interpretable Model-agnostic Explanations).
    """
    
    def __init__(self, model, feature_names: List[str], training_data: np.ndarray, 
                 project_type: str = "generic"):
        """
        Initialize LIME explainer.
        
        Args:
            model: Trained churn prediction model
            feature_names: List of feature names
            training_data: Training data for LIME
            project_type: Type of project for context
        """
        self.model = model
        self.feature_names = feature_names
        self.training_data = training_data
        self.project_type = project_type.lower()
        self.explainer = None
        self.explanation_cache = {}
        
        # Initialize LIME explainer
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize LIME explainer."""
        try:
            # Create LIME tabular explainer
            self.explainer = lime.lime_tabular.LimeTabularExplainer(
                self.training_data,
                feature_names=self.feature_names,
                class_names=['No Churn', 'Churn'],
                mode='classification',
                discretize_continuous=True
            )
        except Exception as e:
            print(f"Warning: Could not initialize LIME explainer: {e}")
            self.explainer = None
    
    def explain_prediction(self, customer_data: Dict, num_features: int = 10) -> Dict[str, Any]:
        """
        Explain a single prediction using LIME.
        
        Args:
            customer_data: Customer data dictionary
            num_features: Number of top features to explain
            
        Returns:
            Dictionary with explanation details
        """
        try:
            # Convert customer data to array
            customer_array = self._dict_to_array(customer_data)
            
            if self.explainer is None:
                return {"error": "LIME explainer not available"}
            
            # Generate LIME explanation
            explanation = self.explainer.explain_instance(
                customer_array[0], 
                self.model.predict_proba, 
                num_features=num_features
            )
            
            # Extract explanation details
            explanation_details = self._extract_explanation_details(explanation)
            
            # Get feature importance
            feature_importance = self._get_feature_importance(explanation)
            
            # Get risk factors
            risk_factors = self._get_risk_factors(explanation)
            
            # Get protective factors
            protective_factors = self._get_protective_factors(explanation)
            
            # Generate explanation text
            explanation_text = self._generate_explanation_text(explanation_details)
            
            return {
                "explanation_details": explanation_details,
                "feature_importance": feature_importance,
                "risk_factors": risk_factors,
                "protective_factors": protective_factors,
                "explanation_text": explanation_text,
                "confidence": self._calculate_confidence(explanation),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {"error": f"Could not explain prediction: {str(e)}"}
    
    def _dict_to_array(self, customer_data: Dict) -> np.ndarray:
        """Convert customer data dictionary to numpy array."""
        array = []
        for feature in self.feature_names:
            value = customer_data.get(feature, 0)
            if isinstance(value, str):
                # Handle categorical variables
                if feature in ['gender', 'contract_type', 'payment_method', 'customer_segment']:
                    # Simple encoding for categorical variables
                    value = hash(value) % 1000  # Simple hash encoding
                else:
                    value = 0
            array.append(float(value))
        return np.array([array])
    
    def _extract_explanation_details(self, explanation) -> List[Dict[str, Any]]:
        """Extract detailed explanation from LIME explanation object."""
        details = []
        
        # Get explanation as list
        explanation_list = explanation.as_list()
        
        for feature, importance in explanation_list:
            details.append({
                'feature': feature,
                'importance': importance,
                'abs_importance': abs(importance),
                'direction': 'increases' if importance > 0 else 'decreases',
                'impact_level': self._get_impact_level(abs(importance))
            })
        
        # Sort by absolute importance
        details.sort(key=lambda x: x['abs_importance'], reverse=True)
        
        return details
    
    def _get_feature_importance(self, explanation) -> Dict[str, float]:
        """Get feature importance from LIME explanation."""
        importance = {}
        explanation_list = explanation.as_list()
        
        for feature, importance_value in explanation_list:
            # Extract feature name (remove value part)
            feature_name = feature.split('=')[0].strip()
            importance[feature_name] = float(importance_value)
        
        return importance
    
    def _get_risk_factors(self, explanation) -> List[Dict[str, Any]]:
        """Get features that increase churn risk."""
        risk_factors = []
        explanation_list = explanation.as_list()
        
        for feature, importance in explanation_list:
            if importance > 0:  # Positive importance increases churn risk
                feature_name = feature.split('=')[0].strip()
                risk_factors.append({
                    'feature': feature_name,
                    'importance': float(importance),
                    'impact': self._get_impact_level(abs(importance)),
                    'description': self._get_feature_description(feature_name, importance)
                })
        
        # Sort by importance
        risk_factors.sort(key=lambda x: x['importance'], reverse=True)
        return risk_factors[:3]  # Top 3 risk factors
    
    def _get_protective_factors(self, explanation) -> List[Dict[str, Any]]:
        """Get features that decrease churn risk."""
        protective_factors = []
        explanation_list = explanation.as_list()
        
        for feature, importance in explanation_list:
            if importance < 0:  # Negative importance decreases churn risk
                feature_name = feature.split('=')[0].strip()
                protective_factors.append({
                    'feature': feature_name,
                    'importance': float(importance),
                    'impact': self._get_impact_level(abs(importance)),
                    'description': self._get_feature_description(feature_name, importance)
                })
        
        # Sort by absolute importance
        protective_factors.sort(key=lambda x: abs(x['importance']), reverse=True)
        return protective_factors[:3]  # Top 3 protective factors
    
    def _get_impact_level(self, importance: float) -> str:
        """Get impact level based on importance magnitude."""
        if importance > 0.1:
            return "high"
        elif importance > 0.05:
            return "medium"
        else:
            return "low"
    
    def _get_feature_description(self, feature: str, importance: float) -> str:
        """Get human-readable description of feature impact."""
        descriptions = {
            'satisfaction_score': f"Satisfaction score {'increases' if importance > 0 else 'decreases'} churn risk",
            'complaints': f"Number of complaints {'increases' if importance > 0 else 'decreases'} churn risk",
            'support_tickets': f"Support tickets {'increase' if importance > 0 else 'decrease'} churn risk",
            'tenure_months': f"Tenure {'increases' if importance < 0 else 'decreases'} churn risk",
            'monthly_charges': f"Monthly charges {'increase' if importance > 0 else 'decrease'} churn risk",
            'engagement_score': f"Engagement score {'increases' if importance < 0 else 'decreases'} churn risk",
            'contract_type': f"Contract type {'increases' if importance > 0 else 'decreases'} churn risk",
            'payment_method': f"Payment method {'increases' if importance > 0 else 'decreases'} churn risk"
        }
        
        return descriptions.get(feature, f"Feature {feature} {'increases' if importance > 0 else 'decreases'} churn risk")
    
    def _generate_explanation_text(self, explanation_details: List[Dict[str, Any]]) -> str:
        """Generate human-readable explanation text."""
        if not explanation_details:
            return "No significant factors identified."
        
        # Get top factors
        top_factors = explanation_details[:3]
        
        explanation_parts = []
        
        for factor in top_factors:
            direction = "increases" if factor['importance'] > 0 else "decreases"
            explanation_parts.append(f"{factor['feature']} {direction} churn risk")
        
        return f"Primary factors: {'; '.join(explanation_parts)}."
    
    def _calculate_confidence(self, explanation) -> float:
        """Calculate confidence in the explanation."""
        try:
            # Get explanation as list
            explanation_list = explanation.as_list()
            
            if not explanation_list:
                return 0.0
            
            # Calculate confidence based on the magnitude of importance values
            max_importance = max(abs(importance) for _, importance in explanation_list)
            
            # Scale to 0-1 range
            confidence = min(max_importance * 5, 1.0)
            
            return confidence
            
        except Exception as e:
            print(f"Error calculating confidence: {e}")
            return 0.0
    
    def explain_batch(self, customer_data_list: List[Dict], num_features: int = 10) -> Dict[str, Any]:
        """
        Explain predictions for a batch of customers.
        
        Args:
            customer_data_list: List of customer data dictionaries
            num_features: Number of top features to explain
            
        Returns:
            Dictionary with batch explanation details
        """
        try:
            if self.explainer is None:
                return {"error": "LIME explainer not available"}
            
            # Generate explanations for each customer
            individual_explanations = []
            
            for customer_data in customer_data_list:
                explanation = self.explain_prediction(customer_data, num_features)
                individual_explanations.append(explanation)
            
            # Calculate aggregate statistics
            all_features = []
            risk_factors_count = {}
            protective_factors_count = {}
            
            for explanation in individual_explanations:
                if "error" not in explanation:
                    # Collect all features
                    for detail in explanation.get("explanation_details", []):
                        all_features.append(detail["feature"])
                    
                    # Count risk factors
                    for risk_factor in explanation.get("risk_factors", []):
                        feature = risk_factor["feature"]
                        risk_factors_count[feature] = risk_factors_count.get(feature, 0) + 1
                    
                    # Count protective factors
                    for protective_factor in explanation.get("protective_factors", []):
                        feature = protective_factor["feature"]
                        protective_factors_count[feature] = protective_factors_count.get(feature, 0) + 1
            
            # Calculate most common factors
            from collections import Counter
            feature_frequency = Counter(all_features)
            most_common_features = feature_frequency.most_common(10)
            
            return {
                "individual_explanations": individual_explanations,
                "most_common_features": most_common_features,
                "risk_factors_frequency": risk_factors_count,
                "protective_factors_frequency": protective_factors_count,
                "total_customers": len(customer_data_list),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {"error": f"Could not explain batch predictions: {str(e)}"}
    
    def get_explanation_summary(self, customer_data: Dict) -> Dict[str, Any]:
        """
        Get a summary of the explanation for a customer.
        
        Args:
            customer_data: Customer data dictionary
            
        Returns:
            Summary dictionary
        """
        explanation = self.explain_prediction(customer_data)
        
        if "error" in explanation:
            return explanation
        
        return {
            "risk_level": self._assess_risk_level(explanation["explanation_details"]),
            "primary_concerns": [rf["feature"] for rf in explanation["risk_factors"][:2]],
            "strengths": [pf["feature"] for pf in explanation["protective_factors"][:2]],
            "explanation": explanation["explanation_text"],
            "confidence": explanation["confidence"]
        }
    
    def _assess_risk_level(self, explanation_details: List[Dict[str, Any]]) -> str:
        """Assess overall risk level based on explanation details."""
        if not explanation_details:
            return "unknown"
        
        # Calculate total risk contribution
        total_risk = sum(detail["importance"] for detail in explanation_details if detail["importance"] > 0)
        
        if total_risk > 0.3:
            return "critical"
        elif total_risk > 0.2:
            return "high"
        elif total_risk > 0.1:
            return "medium"
        else:
            return "low"
    
    def create_explanation_visualization(self, customer_data: Dict, output_path: str = None) -> str:
        """
        Create LIME explanation visualization.
        
        Args:
            customer_data: Customer data dictionary
            output_path: Path to save visualization (optional)
            
        Returns:
            Path to saved visualization or base64 encoded image
        """
        try:
            # Convert customer data to array
            customer_array = self._dict_to_array(customer_data)
            
            if self.explainer is None:
                return None
            
            # Generate explanation
            explanation = self.explainer.explain_instance(
                customer_array[0], 
                self.model.predict_proba, 
                num_features=10
            )
            
            # Create visualization
            import matplotlib.pyplot as plt
            
            # Get explanation as list
            explanation_list = explanation.as_list()
            
            # Create bar plot
            features = [item[0] for item in explanation_list]
            importances = [item[1] for item in explanation_list]
            
            # Color bars based on direction
            colors = ['red' if imp > 0 else 'green' for imp in importances]
            
            plt.figure(figsize=(12, 8))
            bars = plt.barh(features, importances, color=colors, alpha=0.7)
            plt.xlabel('Feature Importance')
            plt.title('LIME Explanation - Feature Contributions to Churn Risk')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            
            # Add value labels on bars
            for bar, importance in zip(bars, importances):
                width = bar.get_width()
                plt.text(width + (0.01 if width >= 0 else -0.01), bar.get_y() + bar.get_height()/2, 
                        f'{importance:.3f}', ha='left' if width >= 0 else 'right', va='center')
            
            plt.tight_layout()
            
            if output_path:
                plt.savefig(output_path, bbox_inches='tight', dpi=300)
                plt.close()
                return output_path
            else:
                # Return base64 encoded image
                import io
                import base64
                
                buffer = io.BytesIO()
                plt.savefig(buffer, format='png', bbox_inches='tight', dpi=300)
                buffer.seek(0)
                image_base64 = base64.b64encode(buffer.getvalue()).decode()
                plt.close()
                
                return f"data:image/png;base64,{image_base64}"
                
        except Exception as e:
            print(f"Error creating visualization: {e}")
            return None
    
    def export_explanations(self, explanations: Dict[str, Any], filepath: str):
        """
        Export explanations to a file.
        
        Args:
            explanations: Explanations dictionary
            filepath: Path to export file
        """
        with open(filepath, 'w') as f:
            json.dump(explanations, f, indent=2)
    
    def get_feature_importance_ranking(self, customer_data: Dict) -> List[Dict[str, Any]]:
        """
        Get ranked feature importance for a customer.
        
        Args:
            customer_data: Customer data dictionary
            
        Returns:
            List of ranked features
        """
        explanation = self.explain_prediction(customer_data)
        
        if "error" in explanation:
            return []
        
        # Get explanation details and sort by importance
        explanation_details = explanation.get("explanation_details", [])
        
        # Sort by absolute importance
        ranked_features = sorted(explanation_details, key=lambda x: x["abs_importance"], reverse=True)
        
        return ranked_features
    
    def compare_explanations(self, customer_data_list: List[Dict]) -> Dict[str, Any]:
        """
        Compare explanations across multiple customers.
        
        Args:
            customer_data_list: List of customer data dictionaries
            
        Returns:
            Dictionary with comparison results
        """
        try:
            explanations = []
            
            for customer_data in customer_data_list:
                explanation = self.explain_prediction(customer_data)
                if "error" not in explanation:
                    explanations.append(explanation)
            
            if not explanations:
                return {"error": "No valid explanations generated"}
            
            # Analyze common patterns
            all_features = []
            risk_factors_all = []
            protective_factors_all = []
            
            for explanation in explanations:
                all_features.extend([detail["feature"] for detail in explanation.get("explanation_details", [])])
                risk_factors_all.extend([rf["feature"] for rf in explanation.get("risk_factors", [])])
                protective_factors_all.extend([pf["feature"] for pf in explanation.get("protective_factors", [])])
            
            # Calculate frequencies
            from collections import Counter
            feature_frequency = Counter(all_features)
            risk_frequency = Counter(risk_factors_all)
            protective_frequency = Counter(protective_factors_all)
            
            return {
                "total_customers": len(explanations),
                "most_common_features": feature_frequency.most_common(10),
                "most_common_risk_factors": risk_frequency.most_common(5),
                "most_common_protective_factors": protective_frequency.most_common(5),
                "explanation_consistency": self._calculate_consistency(explanations),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {"error": f"Could not compare explanations: {str(e)}"}
    
    def _calculate_consistency(self, explanations: List[Dict[str, Any]]) -> float:
        """Calculate consistency across explanations."""
        if len(explanations) < 2:
            return 1.0
        
        # Get top features for each explanation
        top_features_sets = []
        for explanation in explanations:
            explanation_details = explanation.get("explanation_details", [])
            top_features = [detail["feature"] for detail in explanation_details[:5]]
            top_features_sets.append(set(top_features))
        
        # Calculate Jaccard similarity
        similarities = []
        for i in range(len(top_features_sets)):
            for j in range(i + 1, len(top_features_sets)):
                intersection = len(top_features_sets[i] & top_features_sets[j])
                union = len(top_features_sets[i] | top_features_sets[j])
                similarity = intersection / union if union > 0 else 0
                similarities.append(similarity)
        
        return np.mean(similarities) if similarities else 0.0
