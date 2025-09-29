"""
Schema Mapper for Churn Guard

Maps user CSV columns to model features based on project type and user-defined mappings.
Supports SaaS, e-commerce, and mobile app project types with flexible column mapping.
"""

import pandas as pd
from typing import Dict, List, Optional, Union
from enum import Enum
import json
import os


class ProjectType(Enum):
    """Supported project types for churn prediction."""
    SAAS = "saas"
    ECOMMERCE = "ecommerce"
    MOBILE_APP = "mobile_app"
    TELECOM = "telecom"
    GENERIC = "generic"


class SchemaMapper:
    """
    Maps user CSV schemas to model features.
    
    Supports flexible column mapping for different project types and allows
    users to define custom mappings for their specific data structures.
    """
    
    # Default feature mappings for different project types
    DEFAULT_MAPPINGS = {
        ProjectType.SAAS: {
            # Core customer info
            'user_id': 'customer_id',
            'email': 'email',
            'signup_date': 'signup_date',
            'last_login': 'last_activity',
            
            # Usage metrics
            'active_seats': 'usage_intensity',
            'logins_30d': 'engagement_score',
            'feature_adoption': 'feature_usage',
            'session_duration': 'session_time',
            'api_calls': 'api_usage',
            
            # Financial metrics
            'mrr': 'monthly_charges',
            'arr': 'annual_revenue',
            'ltv': 'total_charges',
            'payment_frequency': 'payment_consistency',
            
            # Support metrics
            'support_tickets': 'support_tickets',
            'response_time': 'support_response_time',
            'complaints': 'complaints',
            'satisfaction_score': 'satisfaction_score',
            
            # Product metrics
            'plan_type': 'customer_segment',
            'contract_length': 'contract_type',
            'payment_method': 'payment_method',
            'onboarding_complete': 'onboarding_status'
        },
        
        ProjectType.ECOMMERCE: {
            # Core customer info
            'customer_id': 'customer_id',
            'email': 'email',
            'registration_date': 'signup_date',
            'last_purchase': 'last_activity',
            
            # Purchase behavior
            'orders_30d': 'purchases_last_month',
            'avg_order_value': 'avg_purchase_value',
            'total_spent': 'total_charges',
            'purchase_frequency': 'purchase_consistency',
            
            # Engagement metrics
            'page_views': 'engagement_score',
            'time_on_site': 'session_time',
            'cart_abandonment': 'cart_abandonment_rate',
            'product_views': 'product_engagement',
            
            # Support metrics
            'returns': 'complaints',
            'support_requests': 'support_tickets',
            'satisfaction_rating': 'satisfaction_score',
            
            # Customer segments
            'customer_tier': 'customer_segment',
            'subscription_type': 'contract_type',
            'payment_method': 'payment_method'
        },
        
        ProjectType.MOBILE_APP: {
            # Core user info
            'user_id': 'customer_id',
            'install_date': 'signup_date',
            'last_open': 'last_activity',
            
            # Usage metrics
            'daily_active': 'engagement_score',
            'session_count': 'session_frequency',
            'session_duration': 'session_time',
            'feature_usage': 'feature_adoption',
            'push_opens': 'notification_engagement',
            
            # Financial metrics
            'iap_purchases': 'purchases_last_month',
            'iap_value': 'avg_purchase_value',
            'total_spent': 'total_charges',
            'subscription_active': 'subscription_status',
            
            # Support metrics
            'crash_reports': 'complaints',
            'support_requests': 'support_tickets',
            'app_rating': 'satisfaction_score',
            
            # App metrics
            'app_version': 'product_version',
            'device_type': 'device_category',
            'os_version': 'platform_version'
        },
        
        ProjectType.TELECOM: {
            # Core customer info
            'customer_id': 'customer_id',
            'phone_number': 'contact_info',
            'service_start': 'signup_date',
            'last_usage': 'last_activity',
            
            # Service usage
            'data_usage': 'usage_intensity',
            'call_minutes': 'call_volume',
            'text_messages': 'message_volume',
            'roaming_usage': 'roaming_activity',
            
            # Financial metrics
            'monthly_bill': 'monthly_charges',
            'total_billed': 'total_charges',
            'payment_history': 'payment_consistency',
            'overage_charges': 'overage_fees',
            
            # Support metrics
            'service_calls': 'support_tickets',
            'complaints': 'complaints',
            'satisfaction_score': 'satisfaction_score',
            'network_issues': 'service_issues',
            
            # Service details
            'plan_type': 'customer_segment',
            'contract_length': 'contract_type',
            'payment_method': 'payment_method',
            'service_features': 'service_bundle'
        }
    }
    
    def __init__(self, project_type: ProjectType = ProjectType.GENERIC):
        """
        Initialize schema mapper for specific project type.
        
        Args:
            project_type: Type of project (SaaS, e-commerce, mobile app, etc.)
        """
        self.project_type = project_type
        self.custom_mappings = {}
        self.load_custom_mappings()
    
    def load_custom_mappings(self):
        """Load custom mappings from file if they exist."""
        mapping_file = f"mapper/custom_mappings_{self.project_type.value}.json"
        if os.path.exists(mapping_file):
            try:
                with open(mapping_file, 'r') as f:
                    self.custom_mappings = json.load(f)
            except Exception as e:
                print(f"Warning: Could not load custom mappings: {e}")
    
    def save_custom_mappings(self):
        """Save custom mappings to file."""
        mapping_file = f"mapper/custom_mappings_{self.project_type.value}.json"
        os.makedirs(os.path.dirname(mapping_file), exist_ok=True)
        with open(mapping_file, 'w') as f:
            json.dump(self.custom_mappings, f, indent=2)
    
    def get_available_mappings(self) -> Dict[str, str]:
        """
        Get available column mappings for the current project type.
        
        Returns:
            Dictionary mapping user column names to model feature names
        """
        if self.project_type in self.DEFAULT_MAPPINGS:
            return {**self.DEFAULT_MAPPINGS[self.project_type], **self.custom_mappings}
        return self.custom_mappings
    
    def add_custom_mapping(self, user_column: str, model_feature: str):
        """
        Add custom mapping from user column to model feature.
        
        Args:
            user_column: Column name in user's CSV
            model_feature: Corresponding model feature name
        """
        self.custom_mappings[user_column] = model_feature
        self.save_custom_mappings()
    
    def remove_custom_mapping(self, user_column: str):
        """
        Remove custom mapping.
        
        Args:
            user_column: Column name to remove from mappings
        """
        if user_column in self.custom_mappings:
            del self.custom_mappings[user_column]
            self.save_custom_mappings()
    
    def map_dataframe(self, df: pd.DataFrame, mappings: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """
        Map user DataFrame columns to model features.
        
        Args:
            df: User's DataFrame
            mappings: Optional custom mappings (overrides default)
            
        Returns:
            DataFrame with mapped columns
        """
        if mappings is None:
            mappings = self.get_available_mappings()
        
        # Create mapped DataFrame
        mapped_df = pd.DataFrame()
        
        for user_col, model_feature in mappings.items():
            if user_col in df.columns:
                mapped_df[model_feature] = df[user_col]
            else:
                print(f"Warning: Column '{user_col}' not found in data")
        
        return mapped_df
    
    def suggest_mappings(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Suggest mappings based on column names and data types.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary of suggested mappings
        """
        suggestions = {}
        available_mappings = self.get_available_mappings()
        
        for col in df.columns:
            col_lower = col.lower()
            
            # Look for exact matches first
            for user_col, model_feature in available_mappings.items():
                if col_lower == user_col.lower():
                    suggestions[col] = model_feature
                    break
            
            # Look for partial matches
            if col not in suggestions:
                for user_col, model_feature in available_mappings.items():
                    if any(word in col_lower for word in user_col.lower().split('_')):
                        suggestions[col] = model_feature
                        break
        
        return suggestions
    
    def validate_mappings(self, df: pd.DataFrame, mappings: Dict[str, str]) -> List[str]:
        """
        Validate that mappings are correct and complete.
        
        Args:
            df: User's DataFrame
            mappings: Mappings to validate
            
        Returns:
            List of validation errors
        """
        errors = []
        
        # Check if mapped columns exist
        for user_col in mappings.keys():
            if user_col not in df.columns:
                errors.append(f"Column '{user_col}' not found in data")
        
        # Check for required model features
        required_features = [
            'customer_id', 'monthly_charges', 'total_charges', 
            'satisfaction_score', 'complaints', 'support_tickets'
        ]
        
        mapped_features = set(mappings.values())
        missing_features = set(required_features) - mapped_features
        
        if missing_features:
            errors.append(f"Missing required features: {', '.join(missing_features)}")
        
        return errors
    
    def get_mapping_ui_data(self) -> Dict:
        """
        Get data for mapping UI interface.
        
        Returns:
            Dictionary with mapping interface data
        """
        return {
            'project_type': self.project_type.value,
            'available_mappings': self.get_available_mappings(),
            'custom_mappings': self.custom_mappings,
            'required_features': [
                'customer_id', 'monthly_charges', 'total_charges',
                'satisfaction_score', 'complaints', 'support_tickets'
            ],
            'optional_features': [
                'engagement_score', 'session_time', 'feature_usage',
                'payment_consistency', 'contract_type', 'customer_segment'
            ]
        }
