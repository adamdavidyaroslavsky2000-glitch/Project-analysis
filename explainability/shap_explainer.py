"""
SHAP Explainer for Churn Guard

Provides SHAP-based explanations for churn predictions, showing which features
contributed most to the prediction and in what direction.
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
import warnings
import json
import os
from datetime import datetime


class SHAPExplainer:
    """
    SHAP-based explainer for churn prediction models.
    
    Provides global and local explanations for model predictions using
    SHAP (SHapley Additive exPlanations) values.
    """
    
    def __init__(self, model, feature_names: List[str], project_type: str = "generic"):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained churn prediction model
            feature_names: List of feature names
            project_type: Type of project for context
        """
        self.model = model
        self.feature_names = feature_names
        self.project_type = project_type.lower()
        self.explainer = None
        self.shap_values = None
        self.explanation_cache = {}
        
        # Initialize SHAP explainer
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize SHAP explainer based on model type."""
        try:
            # Try different SHAP explainers based on model type
            if hasattr(self.model, 'predict_proba'):
                # For tree-based models, use TreeExplainer
                if hasattr(self.model, 'estimators_') or hasattr(self.model, 'tree_'):
                    self.explainer = shap.TreeExplainer(self.model)
                else:
                    # For other models, use KernelExplainer
                    self.explainer = shap.KernelExplainer(self.model.predict_proba, 
                                                        np.zeros((1, len(self.feature_names))))
            else:
                # Fallback to KernelExplainer
                self.explainer = shap.KernelExplainer(self.model.predict, 
                                                    np.zeros((1, len(self.feature_names))))
        except Exception as e:
            print(f"Warning: Could not initialize SHAP explainer: {e}")
            self.explainer = None
    
    def explain_prediction(self, customer_data: Dict, background_data: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Explain a single prediction using SHAP values.
        
        Args:
            customer_data: Customer data dictionary
            background_data: Background data for SHAP (optional)
            
        Returns:
            Dictionary with explanation details
        """
        try:
            # Convert customer data to array
            customer_array = self._dict_to_array(customer_data)
            
            # Calculate SHAP values
            if self.explainer is None:
                return {"error": "SHAP explainer not available"}
            
            # Use background data if provided
            if background_data is not None:
                shap_values = self.explainer.shap_values(customer_array, background_data)
            else:
                shap_values = self.explainer.shap_values(customer_array)
            
            # Handle different model outputs
            if isinstance(shap_values, list):
                # Multi-class model
                shap_values = shap_values[1]  # Use positive class (churn)
            
            # Get feature importance
            feature_importance = self._get_feature_importance(shap_values[0])
            
            # Get top contributing features
            top_features = self._get_top_features(shap_values[0], top_k=5)
            
            # Get risk factors
            risk_factors = self._get_risk_factors(shap_values[0])
            
            # Get protective factors
            protective_factors = self._get_protective_factors(shap_values[0])
            
            return {
                "shap_values": shap_values[0].tolist(),
                "feature_importance": feature_importance,
                "top_features": top_features,
                "risk_factors": risk_factors,
                "protective_factors": protective_factors,
                "explanation_text": self._generate_explanation_text(top_features, risk_factors, protective_factors),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {"error": f"Could not explain prediction: {str(e)}"}
    
    def explain_batch(self, customer_data_list: List[Dict], background_data: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Explain predictions for a batch of customers.
        
        Args:
            customer_data_list: List of customer data dictionaries
            background_data: Background data for SHAP (optional)
            
        Returns:
            Dictionary with batch explanation details
        """
        try:
            # Convert to array
            customer_arrays = np.array([self._dict_to_array(data) for data in customer_data_list])
            
            if self.explainer is None:
                return {"error": "SHAP explainer not available"}
            
            # Calculate SHAP values
            if background_data is not None:
                shap_values = self.explainer.shap_values(customer_arrays, background_data)
            else:
                shap_values = self.explainer.shap_values(customer_arrays)
            
            # Handle different model outputs
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class (churn)
            
            # Calculate global feature importance
            global_importance = np.mean(np.abs(shap_values), axis=0)
            global_importance_dict = dict(zip(self.feature_names, global_importance))
            
            # Get most important features globally
            sorted_features = sorted(global_importance_dict.items(), key=lambda x: x[1], reverse=True)
            top_global_features = sorted_features[:10]
            
            # Calculate feature correlations with churn probability
            predictions = self.model.predict_proba(customer_arrays)[:, 1]
            feature_correlations = {}
            
            for i, feature in enumerate(self.feature_names):
                correlation = np.corrcoef(shap_values[:, i], predictions)[0, 1]
                feature_correlations[feature] = correlation if not np.isnan(correlation) else 0
            
            return {
                "global_feature_importance": global_importance_dict,
                "top_global_features": top_global_features,
                "feature_correlations": feature_correlations,
                "individual_explanations": [
                    self.explain_prediction(data) for data in customer_data_list
                ],
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {"error": f"Could not explain batch predictions: {str(e)}"}
    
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
    
    def _get_feature_importance(self, shap_values: np.ndarray) -> Dict[str, float]:
        """Get feature importance from SHAP values."""
        importance = {}
        for i, feature in enumerate(self.feature_names):
            importance[feature] = float(abs(shap_values[i]))
        return importance
    
    def _get_top_features(self, shap_values: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Get top contributing features."""
        feature_contributions = []
        for i, feature in enumerate(self.feature_names):
            feature_contributions.append({
                'feature': feature,
                'shap_value': float(shap_values[i]),
                'importance': float(abs(shap_values[i])),
                'direction': 'increases' if shap_values[i] > 0 else 'decreases'
            })
        
        # Sort by absolute importance
        feature_contributions.sort(key=lambda x: x['importance'], reverse=True)
        return feature_contributions[:top_k]
    
    def _get_risk_factors(self, shap_values: np.ndarray) -> List[Dict[str, Any]]:
        """Get features that increase churn risk."""
        risk_factors = []
        for i, feature in enumerate(self.feature_names):
            if shap_values[i] > 0:  # Positive SHAP value increases churn risk
                risk_factors.append({
                    'feature': feature,
                    'shap_value': float(shap_values[i]),
                    'impact': self._get_impact_level(abs(shap_values[i])),
                    'description': self._get_feature_description(feature, shap_values[i])
                })
        
        # Sort by impact
        risk_factors.sort(key=lambda x: x['shap_value'], reverse=True)
        return risk_factors[:3]  # Top 3 risk factors
    
    def _get_protective_factors(self, shap_values: np.ndarray) -> List[Dict[str, Any]]:
        """Get features that decrease churn risk."""
        protective_factors = []
        for i, feature in enumerate(self.feature_names):
            if shap_values[i] < 0:  # Negative SHAP value decreases churn risk
                protective_factors.append({
                    'feature': feature,
                    'shap_value': float(shap_values[i]),
                    'impact': self._get_impact_level(abs(shap_values[i])),
                    'description': self._get_feature_description(feature, shap_values[i])
                })
        
        # Sort by impact
        protective_factors.sort(key=lambda x: abs(x['shap_value']), reverse=True)
        return protective_factors[:3]  # Top 3 protective factors
    
    def _get_impact_level(self, shap_value: float) -> str:
        """Get impact level based on SHAP value magnitude."""
        if shap_value > 0.1:
            return "high"
        elif shap_value > 0.05:
            return "medium"
        else:
            return "low"
    
    def _get_feature_description(self, feature: str, shap_value: float) -> str:
        """Get human-readable description of feature impact."""
        descriptions = {
            'satisfaction_score': f"Satisfaction score {'increases' if shap_value > 0 else 'decreases'} churn risk",
            'complaints': f"Number of complaints {'increases' if shap_value > 0 else 'decreases'} churn risk",
            'support_tickets': f"Support tickets {'increase' if shap_value > 0 else 'decrease'} churn risk",
            'tenure_months': f"Tenure {'increases' if shap_value < 0 else 'decreases'} churn risk",
            'monthly_charges': f"Monthly charges {'increase' if shap_value > 0 else 'decrease'} churn risk",
            'engagement_score': f"Engagement score {'increases' if shap_value < 0 else 'decreases'} churn risk",
            'contract_type': f"Contract type {'increases' if shap_value > 0 else 'decreases'} churn risk",
            'payment_method': f"Payment method {'increases' if shap_value > 0 else 'decreases'} churn risk"
        }
        
        return descriptions.get(feature, f"Feature {feature} {'increases' if shap_value > 0 else 'decreases'} churn risk")
    
    def _generate_explanation_text(self, top_features: List[Dict], risk_factors: List[Dict], 
                                 protective_factors: List[Dict]) -> str:
        """Generate human-readable explanation text."""
        explanation_parts = []
        
        if risk_factors:
            explanation_parts.append(f"High churn risk due to: {', '.join([rf['feature'] for rf in risk_factors[:2]])}")
        
        if protective_factors:
            explanation_parts.append(f"Protective factors: {', '.join([pf['feature'] for pf in protective_factors[:2]])}")
        
        if top_features:
            main_factor = top_features[0]
            explanation_parts.append(f"Primary factor: {main_factor['feature']} ({main_factor['direction']} churn risk)")
        
        return ". ".join(explanation_parts) + "."
    
    def create_visualization(self, customer_data: Dict, output_path: str = None) -> str:
        """
        Create SHAP visualization for a prediction.
        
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
            
            # Calculate SHAP values
            shap_values = self.explainer.shap_values(customer_array)
            
            # Handle different model outputs
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class (churn)
            
            # Create visualization
            plt.figure(figsize=(10, 6))
            
            # Waterfall plot
            shap.waterfall_plot(self.explainer.expected_value, shap_values[0], 
                              customer_array[0], feature_names=self.feature_names, show=False)
            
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
    
    def get_global_explanations(self, background_data: np.ndarray) -> Dict[str, Any]:
        """
        Get global explanations for the model.
        
        Args:
            background_data: Background data for SHAP calculations
            
        Returns:
            Dictionary with global explanation details
        """
        try:
            if self.explainer is None:
                return {"error": "SHAP explainer not available"}
            
            # Calculate SHAP values for background data
            shap_values = self.explainer.shap_values(background_data)
            
            # Handle different model outputs
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class (churn)
            
            # Calculate global feature importance
            global_importance = np.mean(np.abs(shap_values), axis=0)
            global_importance_dict = dict(zip(self.feature_names, global_importance))
            
            # Get most important features
            sorted_features = sorted(global_importance_dict.items(), key=lambda x: x[1], reverse=True)
            
            # Calculate feature interactions
            interactions = self._calculate_feature_interactions(shap_values, background_data)
            
            return {
                "global_feature_importance": global_importance_dict,
                "top_features": sorted_features[:10],
                "feature_interactions": interactions,
                "model_summary": self._generate_model_summary(global_importance_dict),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {"error": f"Could not generate global explanations: {str(e)}"}
    
    def _calculate_feature_interactions(self, shap_values: np.ndarray, background_data: np.ndarray) -> Dict[str, Any]:
        """Calculate feature interactions."""
        # This is a simplified interaction calculation
        # In practice, you'd want more sophisticated interaction analysis
        
        interactions = {}
        
        # Calculate correlations between features and their SHAP values
        for i, feature1 in enumerate(self.feature_names):
            for j, feature2 in enumerate(self.feature_names):
                if i < j:  # Avoid duplicates
                    correlation = np.corrcoef(background_data[:, i], background_data[:, j])[0, 1]
                    if not np.isnan(correlation) and abs(correlation) > 0.3:
                        interactions[f"{feature1}_{feature2}"] = {
                            "correlation": float(correlation),
                            "strength": "strong" if abs(correlation) > 0.7 else "moderate"
                        }
        
        return interactions
    
    def _generate_model_summary(self, global_importance: Dict[str, float]) -> str:
        """Generate a summary of the model's behavior."""
        top_features = sorted(global_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        
        summary = f"The model primarily considers {', '.join([f[0] for f in top_features[:3]])} as the most important factors for churn prediction. "
        
        if 'satisfaction_score' in [f[0] for f in top_features[:3]]:
            summary += "Customer satisfaction is a key predictor of churn. "
        
        if 'complaints' in [f[0] for f in top_features[:3]]:
            summary += "The number of complaints strongly influences churn probability. "
        
        if 'tenure_months' in [f[0] for f in top_features[:3]]:
            summary += "Customer tenure is an important factor in retention. "
        
        return summary
    
    def export_explanations(self, explanations: Dict[str, Any], filepath: str):
        """
        Export explanations to a file.
        
        Args:
            explanations: Explanations dictionary
            filepath: Path to export file
        """
        with open(filepath, 'w') as f:
            json.dump(explanations, f, indent=2)
    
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
            "risk_level": self._assess_risk_level(explanation["shap_values"]),
            "primary_concerns": [rf["feature"] for rf in explanation["risk_factors"][:2]],
            "strengths": [pf["feature"] for pf in explanation["protective_factors"][:2]],
            "explanation": explanation["explanation_text"],
            "confidence": self._calculate_confidence(explanation["shap_values"])
        }
    
    def _assess_risk_level(self, shap_values: np.ndarray) -> str:
        """Assess overall risk level based on SHAP values."""
        total_risk = np.sum([sv for sv in shap_values if sv > 0])
        
        if total_risk > 0.3:
            return "critical"
        elif total_risk > 0.2:
            return "high"
        elif total_risk > 0.1:
            return "medium"
        else:
            return "low"
    
    def _calculate_confidence(self, shap_values: np.ndarray) -> float:
        """Calculate confidence in the explanation."""
        # Confidence based on the magnitude of SHAP values
        max_shap = np.max(np.abs(shap_values))
        return min(max_shap * 2, 1.0)  # Scale to 0-1 range
