#!/usr/bin/env python3
"""
Google Custom Search Engine client for market intelligence.
Searches for competitors and extracts pricing information.
"""

import os
import json
import logging
import re
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import requests

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SearchResult:
    """Search result from Google CSE."""
    title: str
    link: str
    snippet: str
    extracted_price: Optional[str] = None
    price_numeric: Optional[float] = None
    currency: Optional[str] = None

class GoogleCSEClient:
    """Google Custom Search Engine client."""
    
    def __init__(self, api_key: Optional[str] = None, cse_id: Optional[str] = None):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.cse_id = cse_id or os.getenv("GOOGLE_CSE_ID")
        self.base_url = "https://www.googleapis.com/customsearch/v1"
        self.max_results = 20
        self.timeout = 20
        self.retry_attempts = 3
        self.backoff_factor = 2
        
    def _extract_price(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Extract price information from text.
        
        Args:
            text: Text to extract price from
            
        Returns:
            Dict with price info or None
        """
        # Price patterns
        price_patterns = [
            r'\$(\d+(?:,\d{3})*(?:\.\d{2})?)',  # $1,234.56
            r'€(\d+(?:,\d{3})*(?:\.\d{2})?)',   # €1,234.56
            r'£(\d+(?:,\d{3})*(?:\.\d{2})?)',   # £1,234.56
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:USD|dollars?|dollars)',  # 1234 USD
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:EUR|euros?)',  # 1234 EUR
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:GBP|pounds?)',  # 1234 GBP
        ]
        
        for pattern in price_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                price_str = match.group(1).replace(',', '')
                try:
                    price_numeric = float(price_str)
                    
                    # Determine currency
                    currency = "USD"
                    if '$' in match.group(0):
                        currency = "USD"
                    elif '€' in match.group(0) or 'EUR' in match.group(0).upper():
                        currency = "EUR"
                    elif '£' in match.group(0) or 'GBP' in match.group(0).upper():
                        currency = "GBP"
                    
                    return {
                        "price_str": match.group(0),
                        "price_numeric": price_numeric,
                        "currency": currency
                    }
                except ValueError:
                    continue
        
        return None
    
    def _clean_text(self, text: str) -> str:
        """Clean text by removing common noise."""
        # Remove common prefixes/suffixes
        text = re.sub(r'^(About|Overview|Description):\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        return text.strip()
    
    def _mock_search(self, query_terms: List[str], n: int) -> List[SearchResult]:
        """Mock search results for development/testing."""
        logger.info("Using mock Google CSE results (no API key provided)")
        
        mock_results = [
            SearchResult(
                title="Example Competitor 1",
                link="https://example1.com",
                snippet="Leading SaaS platform starting at $49/month with enterprise features",
                extracted_price="$49/month",
                price_numeric=49.0,
                currency="USD"
            ),
            SearchResult(
                title="Example Competitor 2",
                link="https://example2.com",
                snippet="Advanced analytics solution with pricing from $29/user/month",
                extracted_price="$29/user/month",
                price_numeric=29.0,
                currency="USD"
            ),
            SearchResult(
                title="Example Competitor 3",
                link="https://example3.com",
                snippet="Enterprise-grade platform with custom pricing",
                extracted_price=None,
                price_numeric=None,
                currency=None
            )
        ]
        
        return mock_results[:n]
    
    def search_competitors(self, query_terms: List[str], n: int = 20) -> List[SearchResult]:
        """
        Search for competitors using Google CSE.
        
        Args:
            query_terms: List of search terms
            n: Maximum number of results
            
        Returns:
            List of SearchResult objects
        """
        if not self.api_key or not self.cse_id:
            return self._mock_search(query_terms, n)
        
        results = []
        query = " ".join(query_terms)
        
        try:
            # Search with pagination
            start_index = 1
            while len(results) < n and start_index <= 90:  # Google CSE limit
                params = {
                    "key": self.api_key,
                    "cx": self.cse_id,
                    "q": query,
                    "num": min(10, n - len(results)),  # Max 10 per request
                    "start": start_index
                }
                
                logger.info(f"Searching Google CSE: {query} (start: {start_index})")
                
                response = requests.get(
                    self.base_url,
                    params=params,
                    timeout=self.timeout
                )
                response.raise_for_status()
                
                data = response.json()
                items = data.get("items", [])
                
                if not items:
                    break
                
                for item in items:
                    title = self._clean_text(item.get("title", ""))
                    link = item.get("link", "")
                    snippet = self._clean_text(item.get("snippet", ""))
                    
                    # Extract price information
                    price_info = self._extract_price(snippet)
                    
                    result = SearchResult(
                        title=title,
                        link=link,
                        snippet=snippet,
                        extracted_price=price_info["price_str"] if price_info else None,
                        price_numeric=price_info["price_numeric"] if price_info else None,
                        currency=price_info["currency"] if price_info else None
                    )
                    
                    results.append(result)
                    
                    if len(results) >= n:
                        break
                
                # Check if there are more results
                queries = data.get("queries", {})
                next_page = queries.get("nextPage", [])
                if not next_page:
                    break
                
                start_index = next_page[0].get("startIndex", start_index + 10)
                
                # Rate limiting
                time.sleep(1)
            
            logger.info(f"Found {len(results)} competitor results")
            return results
            
        except requests.RequestException as e:
            logger.error(f"Google CSE request failed: {e}")
            return self._mock_search(query_terms, n)
        except Exception as e:
            logger.error(f"Unexpected error in Google CSE search: {e}")
            return self._mock_search(query_terms, n)
    
    def search_domain_specific(self, domain: str, region: str = "Global") -> List[SearchResult]:
        """
        Search for competitors in a specific domain.
        
        Args:
            domain: Business domain (SaaS, E-commerce, etc.)
            region: Geographic region
            
        Returns:
            List of SearchResult objects
        """
        # Domain-specific search terms
        domain_terms = {
            "SaaS": ["customer analytics", "retention platform", "churn prediction"],
            "E-commerce": ["ecommerce analytics", "retail analytics", "customer insights"],
            "Mobile App": ["mobile analytics", "app retention", "user engagement"],
            "Fintech": ["fintech analytics", "financial services", "banking analytics"]
        }
        
        base_terms = domain_terms.get(domain, ["analytics", "retention", "churn"])
        
        # Add region-specific terms
        if region != "Global":
            base_terms.append(region)
        
        return self.search_competitors(base_terms, n=20)

def search_competitors(query_terms: List[str], n: int = 20) -> List[Dict[str, Any]]:
    """
    Convenience function for competitor search.
    
    Args:
        query_terms: List of search terms
        n: Maximum number of results
        
    Returns:
        List of result dictionaries
    """
    client = GoogleCSEClient()
    results = client.search_competitors(query_terms, n)
    
    return [
        {
            "title": result.title,
            "link": result.link,
            "snippet": result.snippet,
            "extracted_price": result.extracted_price,
            "price_numeric": result.price_numeric,
            "currency": result.currency
        }
        for result in results
    ]

if __name__ == "__main__":
    # Test the client
    test_terms = ["customer analytics", "retention platform", "churn prediction"]
    results = search_competitors(test_terms, n=5)
    
    print("Search Results:")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']}")
        print(f"   Link: {result['link']}")
        print(f"   Price: {result['extracted_price']}")
        print(f"   Snippet: {result['snippet'][:100]}...")
        print()
