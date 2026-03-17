"""
Wikipedia Live Retriever
=========================
Fetches evidence from Wikipedia IN REAL-TIME for any claim.

WHY THIS EXISTS:
  - TF-IDF only searches documents we've already downloaded
  - For real-world use, users ask about ANYTHING (politics, celebs, sports)
  - We can't download ALL of Wikipedia (12+ GB)
  - Solution: Query Wikipedia's FREE API live, get fresh evidence

HOW IT WORKS:
  1. Extract key terms from the claim ("Vijay TVK leader")
  2. Search Wikipedia for matching articles
  3. Fetch the article summaries/content
  4. Return as evidence documents for NLI verification

EXAMPLE:
  Claim: "Donald Trump is the current president"
  → Searches Wikipedia for "Donald Trump president"
  → Gets article: "Donald Trump served as 45th president 2017-2021..."
  → NLI model can now verify: REFUTES (he's not current president)

API: https://en.wikipedia.org/api/rest_v1/
  - FREE, no API key needed
  - Rate limit: ~200 requests/sec (more than enough)
  - Returns clean text (no HTML parsing needed)
"""

import re
import time
from typing import List, Dict, Optional

import requests
from loguru import logger


class WikipediaRetriever:
    """
    Live Wikipedia retriever — works for ANY topic, no local data needed.
    
    Uses Wikipedia's REST API to search and fetch article content.
    Falls back gracefully if Wikipedia is unreachable.
    """
    
    # Wikipedia API endpoints
    SEARCH_URL = "https://en.wikipedia.org/w/api.php"
    SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
    
    def __init__(self, top_k: int = 5, max_chars_per_doc: int = 1000):
        """
        Args:
            top_k: Number of Wikipedia articles to retrieve per query
            max_chars_per_doc: Max characters to extract per article
                              (keeps evidence focused, not entire articles)
        """
        self.top_k = top_k
        self.max_chars_per_doc = max_chars_per_doc
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "FactVerificationBot/1.0 (Student NLP Project)"
        })
        # Simple cache to avoid repeated API calls
        self._cache: Dict[str, List[Dict]] = {}
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Search Wikipedia and return relevant article excerpts.
        
        Args:
            query: The claim or search query
            top_k: Override default number of results
            
        Returns:
            List of dicts with keys: 'doc_id', 'text', 'score', 'retriever'
        """
        k = top_k or self.top_k
        
        # Check cache first
        cache_key = f"{query}:{k}"
        if cache_key in self._cache:
            logger.debug(f"Wikipedia cache hit for: '{query[:50]}'")
            return self._cache[cache_key]
        
        results = []
        
        try:
            # Step 1: Search Wikipedia for relevant articles
            search_results = self._search_articles(query, k)
            
            if not search_results:
                logger.debug(f"Wikipedia: No results for '{query[:50]}'")
                return []
            
            # Step 2: Fetch summaries for each article
            for i, article in enumerate(search_results[:k]):
                title = article["title"]
                snippet = article.get("snippet", "")
                
                # Try to get full summary
                summary = self._get_article_summary(title)
                
                if summary:
                    text = summary
                elif snippet:
                    # Fall back to search snippet (HTML-cleaned)
                    text = self._clean_html(snippet)
                else:
                    continue
                
                # Truncate to max_chars but at sentence boundary
                text = self._truncate_at_sentence(text, self.max_chars_per_doc)
                
                if len(text.strip()) < 20:  # Skip very short results
                    continue
                
                # Score: higher rank = higher score (simple but effective)
                score = 1.0 - (i * 0.1)  # 1.0, 0.9, 0.8, ...
                
                results.append({
                    "doc_id": f"wiki_{title.replace(' ', '_')}",
                    "text": text,
                    "score": max(score, 0.1),
                    "retriever": "wikipedia",
                    "title": title,
                    "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                })
            
            # Cache results
            self._cache[cache_key] = results
            logger.debug(f"Wikipedia: Found {len(results)} articles for '{query[:50]}'")
            
        except Exception as e:
            logger.warning(f"Wikipedia retrieval failed: {e}")
            # Graceful fallback — return empty, don't crash the pipeline
            return []
        
        return results
    
    def _search_articles(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Search Wikipedia for articles matching the query.
        
        Uses the MediaWiki Action API (opensearch + search).
        """
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
            "srprop": "snippet|titlesnippet",
        }
        
        try:
            resp = self.session.get(self.SEARCH_URL, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            return data.get("query", {}).get("search", [])
        except requests.RequestException as e:
            logger.warning(f"Wikipedia search failed: {e}")
            return []
    
    def _get_article_summary(self, title: str) -> Optional[str]:
        """
        Get the summary/extract of a Wikipedia article.
        
        Uses the REST API which returns clean text (no HTML).
        """
        url = self.SUMMARY_URL.format(title=requests.utils.quote(title))
        
        try:
            resp = self.session.get(url, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("extract", "")
            return None
        except requests.RequestException:
            return None
    
    def _clean_html(self, text: str) -> str:
        """Remove HTML tags from Wikipedia search snippets."""
        clean = re.sub(r'<[^>]+>', '', text)
        clean = clean.replace("&quot;", '"').replace("&amp;", "&")
        clean = clean.replace("&lt;", "<").replace("&gt;", ">")
        return clean.strip()
    
    def _truncate_at_sentence(self, text: str, max_chars: int) -> str:
        """Truncate text at a sentence boundary to keep it readable."""
        if len(text) <= max_chars:
            return text
        
        # Find the last sentence end before max_chars
        truncated = text[:max_chars]
        last_period = max(
            truncated.rfind('. '),
            truncated.rfind('.\n'),
            truncated.rfind('? '),
            truncated.rfind('! '),
        )
        
        if last_period > max_chars * 0.5:  # At least half the content
            return truncated[:last_period + 1]
        return truncated + "..."
    
    def batch_retrieve(self, queries: List[str], top_k: Optional[int] = None) -> List[List[Dict]]:
        """Retrieve for multiple queries."""
        results = []
        for query in queries:
            results.append(self.retrieve(query, top_k))
            time.sleep(0.1)  # Be nice to Wikipedia's servers
        return results


# Quick test
if __name__ == "__main__":
    retriever = WikipediaRetriever(top_k=3)
    
    test_queries = [
        "Donald Trump president",
        "Vijay actor politician",
        "Eiffel Tower location",
        "Python programming language",
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        results = retriever.retrieve(query)
        for r in results:
            print(f"  [{r['score']:.1f}] {r['title']}")
            print(f"       {r['text'][:150]}...")
            print()
