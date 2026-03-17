"""
Hybrid Retriever
=================
Combines TF-IDF (keyword matching) + DPR (semantic understanding).

WHY COMBINE BOTH?
- TF-IDF is good at exact keyword matches: "Barack Obama born Hawaii"
- DPR is good at understanding meaning: "Where was Obama born?" → finds "Hawaii is Obama's birthplace"
- Together they cover each other's weaknesses!

HOW IT WORKS:
1. Run TF-IDF retrieval → get top K documents by keywords
2. Run DPR retrieval → get top K documents by meaning
3. Merge results using Reciprocal Rank Fusion (RRF)
4. Return combined top-K results

RECIPROCAL RANK FUSION (RRF):
- Simple way to combine rankings from different systems
- Score = sum of 1/(rank + 60) across all systems
- Documents that appear in BOTH systems get higher scores
- The "60" is a constant that prevents top-ranked docs from dominating
"""

from typing import List, Dict, Optional
from collections import defaultdict

from loguru import logger

from src.retrieval.tfidf_retriever import TfidfRetriever
from src.retrieval.dpr_retriever import DprRetriever


class HybridRetriever:
    """
    Combines TF-IDF and DPR retrieval using Reciprocal Rank Fusion.
    
    This is the main retriever you'll use in the pipeline.
    """
    
    def __init__(
        self,
        tfidf_retriever: Optional[TfidfRetriever] = None,
        dpr_retriever: Optional[DprRetriever] = None,
        tfidf_weight: float = 0.4,
        dpr_weight: float = 0.6,
        top_k: int = 10,
        rrf_k: int = 60
    ):
        """
        Args:
            tfidf_retriever: Pre-configured TF-IDF retriever
            dpr_retriever: Pre-configured DPR retriever
            tfidf_weight: Weight for TF-IDF results (0.0 to 1.0)
            dpr_weight: Weight for DPR results (0.0 to 1.0)
            top_k: Final number of documents to return
            rrf_k: RRF constant (default 60, standard value from research)
        """
        self.tfidf = tfidf_retriever or TfidfRetriever()
        self.dpr = dpr_retriever or DprRetriever()
        self.tfidf_weight = tfidf_weight
        self.dpr_weight = dpr_weight
        self.top_k = top_k
        self.rrf_k = rrf_k
        
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Retrieve documents using both TF-IDF and DPR, then fuse results.
        
        Args:
            query: The claim to find evidence for
            top_k: Number of results to return
            
        Returns:
            Merged list of documents sorted by combined score
        """
        k = top_k or self.top_k
        
        # Get more results from each retriever, then merge & trim
        fetch_k = k * 2
        
        # Retrieve from both systems
        tfidf_results = []
        dpr_results = []
        
        if self.tfidf.is_fitted:
            tfidf_results = self.tfidf.retrieve(query, top_k=fetch_k)
        
        if self.dpr.is_indexed:
            dpr_results = self.dpr.retrieve(query, top_k=fetch_k)
        
        # If only one retriever is available, use just that one
        if not tfidf_results and not dpr_results:
            raise RuntimeError("No retriever is ready! Fit TF-IDF or build DPR index first.")
        if not tfidf_results:
            return dpr_results[:k]
        if not dpr_results:
            return tfidf_results[:k]
        
        # Fuse results using RRF
        merged = self._reciprocal_rank_fusion(tfidf_results, dpr_results)
        
        logger.debug(f"Hybrid retrieval: {len(merged)} docs for '{query[:50]}...'")
        return merged[:k]
    
    def _reciprocal_rank_fusion(
        self,
        results_a: List[Dict],
        results_b: List[Dict]
    ) -> List[Dict]:
        """
        Merge two ranked lists using Reciprocal Rank Fusion.
        
        RRF Score for each document = 
            weight_a * (1 / (rank_in_a + rrf_k)) + weight_b * (1 / (rank_in_b + rrf_k))
        
        Documents appearing in both lists get higher scores.
        """
        # Track scores and document info by doc_id
        scores = defaultdict(float)
        doc_info = {}
        
        # Process TF-IDF results
        for rank, doc in enumerate(results_a):
            doc_id = doc["doc_id"]
            rrf_score = self.tfidf_weight * (1.0 / (rank + self.rrf_k))
            scores[doc_id] += rrf_score
            doc_info[doc_id] = {
                "doc_id": doc_id,
                "text": doc["text"],
                "retriever": "hybrid"
            }
        
        # Process DPR results
        for rank, doc in enumerate(results_b):
            doc_id = doc["doc_id"]
            rrf_score = self.dpr_weight * (1.0 / (rank + self.rrf_k))
            scores[doc_id] += rrf_score
            doc_info[doc_id] = {
                "doc_id": doc_id,
                "text": doc["text"],
                "retriever": "hybrid"
            }
        
        # Sort by combined score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        
        results = []
        for doc_id in sorted_ids:
            info = doc_info[doc_id]
            info["score"] = scores[doc_id]
            results.append(info)
        
        return results
