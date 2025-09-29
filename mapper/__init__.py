"""
Data Mapper Module for Churn Guard

This module provides functionality to map user CSV schemas to the model's expected features.
Supports different project types (SaaS, e-commerce, mobile apps) with flexible mapping.
"""

from .schema_mapper import SchemaMapper, ProjectType
from .feature_extractor import FeatureExtractor

__all__ = ['SchemaMapper', 'ProjectType', 'FeatureExtractor']
