"""
TF-IDF Retriever
=================
Uses Term Frequency - Inverse Document Frequency to find relevant documents
for a given claim using keyword matching.

HOW IT WORKS:
1. Build a vocabulary from all documents (fit)
2. Convert each document into a TF-IDF vector (numbers)
3. When a claim comes in, convert it to a TF-IDF vector too
4. Find documents whose vectors are most similar to the claim vector
5. Return top-K most similar documents

SIMPLE ANALOGY:
- Imagine each document is described by which words it contains
- TF-IDF gives higher scores to rare, important words
- "the" gets low score (appears everywhere)
- "Einstein" gets high score (appears in few documents)
- We find documents that share important words with the claim
"""

import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from loguru import logger

from src.config import TFIDF_MAX_FEATURES, TFIDF_TOP_K, INDEX_DIR


class TfidfRetriever:
    """
    TF-IDF based document retriever.
    
    This is the SIMPLE retriever — it matches keywords.
    Good for finding documents that share exact words with the claim.
    Bad at understanding meaning (e.g., "car" vs "automobile").
    """
    
    def __init__(self, max_features: int = TFIDF_MAX_FEATURES, top_k: int = TFIDF_TOP_K):
        """
        Args:
            max_features: Maximum number of unique words to consider.
                         Higher = more accurate but slower and more memory.
            top_k: Number of top documents to return per query.
        """
        self.max_features = max_features
        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",      # Remove common words like "the", "is", "at"
            ngram_range=(1, 2),        # Consider single words AND pairs of words
            dtype=np.float32           # Use less memory
        )
        self.tfidf_matrix = None       # Will hold the document vectors
        self.documents = []             # Will hold the original document texts
        self.doc_ids = []               # Will hold document identifiers
        self.is_fitted = False          # Have we built the index yet?
        
    def fit(self, documents: List[str], doc_ids: Optional[List[str]] = None) -> None:
        """
        Build the TF-IDF index from a list of documents.
        
        This is like creating a searchable phone book from all documents.
        Run this ONCE on your entire corpus.
        
        Args:
            documents: List of document texts (e.g., Wikipedia paragraphs)
            doc_ids: Optional list of document identifiers
        """
        logger.info(f"Building TF-IDF index with {len(documents)} documents...")
        
        self.documents = documents
        self.doc_ids = doc_ids if doc_ids else [str(i) for i in range(len(documents))]
        
        # This does two things:
        # 1. Learn the vocabulary (which words exist)
        # 2. Convert all documents to TF-IDF vectors
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        
        self.is_fitted = True
        logger.info(f"TF-IDF index built. Matrix shape: {self.tfidf_matrix.shape}")
        logger.info(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Find the most relevant documents for a given claim/query.
        
        Args:
            query: The claim to find evidence for
            top_k: Override default number of results
            
        Returns:
            List of dicts with keys: 'doc_id', 'text', 'score'
            Sorted by relevance (highest score first)
        """
        if not self.is_fitted:
            raise RuntimeError("Retriever not fitted! Call .fit() first with your documents.")
        
        k = top_k or self.top_k
        
        # Convert the query to a TF-IDF vector (same space as documents)
        query_vector = self.vectorizer.transform([query])
        
        # Compute cosine similarity between query and ALL documents
        # Cosine similarity: 1.0 = identical, 0.0 = completely different
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get indices of top-K most similar documents
        top_indices = np.argsort(similarities)[-k:][::-1]  # Sort descending
        
        # Build results
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include if there's SOME similarity
                results.append({
                    "doc_id": self.doc_ids[idx],
                    "text": self.documents[idx],
                    "score": float(similarities[idx]),
                    "retriever": "tfidf"
                })
        
        logger.debug(f"TF-IDF retrieved {len(results)} documents for: '{query[:50]}...'")
        return results
    
    def batch_retrieve(self, queries: List[str], top_k: Optional[int] = None) -> List[List[Dict]]:
        """
        Retrieve documents for multiple queries at once (faster than one-by-one).
        
        Args:
            queries: List of claims
            top_k: Override default number of results
            
        Returns:
            List of result lists (one per query)
        """
        if not self.is_fitted:
            raise RuntimeError("Retriever not fitted! Call .fit() first.")
        
        k = top_k or self.top_k
        
        # Convert ALL queries to vectors at once (batch processing = faster)
        query_vectors = self.vectorizer.transform(queries)
        
        # Compute similarities for all queries at once
        similarities = cosine_similarity(query_vectors, self.tfidf_matrix)
        
        all_results = []
        for i, query in enumerate(queries):
            top_indices = np.argsort(similarities[i])[-k:][::-1]
            results = []
            for idx in top_indices:
                if similarities[i][idx] > 0:
                    results.append({
                        "doc_id": self.doc_ids[idx],
                        "text": self.documents[idx],
                        "score": float(similarities[i][idx]),
                        "retriever": "tfidf"
                    })
            all_results.append(results)
        
        logger.info(f"Batch TF-IDF retrieval done for {len(queries)} queries")
        return all_results
    
    def save(self, path: Optional[Path] = None) -> None:
        """Save the TF-IDF index to disk so we don't rebuild every time."""
        save_path = path or (INDEX_DIR / "tfidf_index.pkl")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "vectorizer": self.vectorizer,
            "tfidf_matrix": self.tfidf_matrix,
            "documents": self.documents,
            "doc_ids": self.doc_ids,
        }
        with open(save_path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"TF-IDF index saved to {save_path}")
    
    def load(self, path: Optional[Path] = None) -> None:
        """Load a previously saved TF-IDF index."""
        load_path = path or (INDEX_DIR / "tfidf_index.pkl")
        
        with open(load_path, "rb") as f:
            data = pickle.load(f)
        
        self.vectorizer = data["vectorizer"]
        self.tfidf_matrix = data["tfidf_matrix"]
        self.documents = data["documents"]
        self.doc_ids = data["doc_ids"]
        self.is_fitted = True
        logger.info(f"TF-IDF index loaded from {load_path}. {len(self.documents)} documents.")
