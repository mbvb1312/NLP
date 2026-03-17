"""
DPR (Dense Passage Retriever) + FAISS
======================================
Uses AI models to understand MEANING of text, not just keywords.

HOW IT WORKS:
1. A neural network converts each document into a "dense vector" (embedding)
   - Think of it as converting text → list of 768 numbers
   - Similar meaning → similar numbers
2. FAISS stores all document vectors in a special data structure
3. When a claim comes in, convert it to a vector too
4. FAISS finds the most similar document vectors SUPER FAST
5. Return the matching documents

WHY IS THIS BETTER THAN TF-IDF?
- TF-IDF: "car" and "automobile" are completely different words → score 0
- DPR: "car" and "automobile" have similar meaning → high score
- DPR understands synonyms, paraphrases, and context

FAISS (Facebook AI Similarity Search):
- Library to search through millions of vectors in milliseconds
- Without FAISS: checking 5 million documents takes minutes
- With FAISS: same search takes milliseconds
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
from loguru import logger

# torch is imported lazily when needed (so project works without it for TF-IDF mode)
torch = None

from src.config import (
    DPR_MODEL_NAME, DPR_CTX_MODEL_NAME, DPR_TOP_K,
    INDEX_DIR, FAISS_INDEX_TYPE
)


class DprRetriever:
    """
    Dense Passage Retrieval using HuggingFace DPR models + FAISS.
    
    Uses two separate models:
    1. Question Encoder: converts claims/questions into vectors
    2. Context Encoder: converts documents/passages into vectors
    
    Why two models? Because questions and answers are written differently,
    so they need different "translators" to convert them to the same vector space.
    """
    
    def __init__(
        self,
        question_model_name: str = DPR_MODEL_NAME,
        context_model_name: str = DPR_CTX_MODEL_NAME,
        top_k: int = DPR_TOP_K,
        device: Optional[str] = None
    ):
        """
        Args:
            question_model_name: HuggingFace model for encoding claims
            context_model_name: HuggingFace model for encoding documents
            top_k: Number of documents to return
            device: "cuda" for GPU, "cpu" for CPU (auto-detects if None)
        """
        self.question_model_name = question_model_name
        self.context_model_name = context_model_name
        self.top_k = top_k
        
        # Auto-detect GPU (deferred until torch is loaded)
        self._user_device = device
        self.device = device or "cpu"
        logger.info(f"DPR will use device: {self.device} (may change when model loads)")
        
        # Models will be loaded lazily (only when needed)
        self.question_encoder = None
        self.question_tokenizer = None
        self.context_encoder = None
        self.context_tokenizer = None
        
        # FAISS index
        self.index = None
        self.documents = []
        self.doc_ids = []
        self.is_indexed = False
        
    def _load_models(self):
        """Load the DPR models. Called automatically when first needed."""
        global torch
        import torch as _torch
        torch = _torch
        from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer
        from transformers import DPRContextEncoder, DPRContextEncoderTokenizer
        
        if self.question_encoder is None:
            logger.info(f"Loading question encoder: {self.question_model_name}")
            self.question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(
                self.question_model_name
            )
            self.question_encoder = DPRQuestionEncoder.from_pretrained(
                self.question_model_name
            ).to(self.device)
            self.question_encoder.eval()  # Set to evaluation mode (no training)
            
        if self.context_encoder is None:
            logger.info(f"Loading context encoder: {self.context_model_name}")
            self.context_tokenizer = DPRContextEncoderTokenizer.from_pretrained(
                self.context_model_name
            )
            self.context_encoder = DPRContextEncoder.from_pretrained(
                self.context_model_name
            ).to(self.device)
            self.context_encoder.eval()
            
        logger.info("DPR models loaded successfully!")
    
    def _encode_queries(self, queries: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Convert claims/queries into vectors using the question encoder.
        
        Args:
            queries: List of claim texts
            batch_size: How many to process at once (lower = less memory)
            
        Returns:
            numpy array of shape (num_queries, 768)
        """
        self._load_models()
        
        all_embeddings = []
        
        for i in range(0, len(queries), batch_size):
            batch = queries[i:i + batch_size]
            
            # Tokenize: convert text to numbers the model understands
            inputs = self.question_tokenizer(
                batch,
                padding=True,          # Make all sequences same length
                truncation=True,       # Cut off if too long
                max_length=256,        # Max 256 tokens
                return_tensors="pt"    # Return PyTorch tensors
            ).to(self.device)
            
            # Get embeddings (no gradient calculation needed = faster + less memory)
            with torch.no_grad():
                outputs = self.question_encoder(**inputs)
                embeddings = outputs.pooler_output.cpu().numpy()
            
            all_embeddings.append(embeddings)
        
        return np.vstack(all_embeddings)
    
    def _encode_documents(self, documents: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Convert documents into vectors using the context encoder.
        
        Args:
            documents: List of document texts
            batch_size: How many to process at once
            
        Returns:
            numpy array of shape (num_documents, 768)
        """
        self._load_models()
        
        all_embeddings = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            inputs = self.context_tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.context_encoder(**inputs)
                embeddings = outputs.pooler_output.cpu().numpy()
            
            all_embeddings.append(embeddings)
            
            if (i + batch_size) % 1000 == 0:
                logger.info(f"Encoded {i + batch_size}/{len(documents)} documents")
        
        return np.vstack(all_embeddings)
    
    def build_index(
        self,
        documents: List[str],
        doc_ids: Optional[List[str]] = None,
        batch_size: int = 32
    ) -> None:
        """
        Build the FAISS index from documents.
        
        This encodes ALL documents into vectors and stores them in FAISS.
        This is SLOW (hours for millions of docs) but only done ONCE.
        After building, save the index and reload it next time.
        
        Args:
            documents: List of document texts
            doc_ids: Optional document identifiers
            batch_size: Encoding batch size
        """
        import faiss
        
        logger.info(f"Building FAISS index with {len(documents)} documents...")
        
        self.documents = documents
        self.doc_ids = doc_ids if doc_ids else [str(i) for i in range(len(documents))]
        
        # Step 1: Encode all documents into vectors
        logger.info("Step 1/2: Encoding documents into vectors...")
        doc_embeddings = self._encode_documents(documents, batch_size=batch_size)
        
        # Step 2: Build FAISS index
        logger.info("Step 2/2: Building FAISS index...")
        embedding_dim = doc_embeddings.shape[1]  # Usually 768
        
        if FAISS_INDEX_TYPE == "flat":
            # Exact search - accurate but slower for huge datasets
            self.index = faiss.IndexFlatIP(embedding_dim)  # IP = Inner Product
        else:
            # Approximate search - faster but slightly less accurate
            nlist = min(100, len(documents) // 10)  # Number of clusters
            quantizer = faiss.IndexFlatIP(embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dim, nlist)
            self.index.train(doc_embeddings)
        
        # Normalize vectors (so inner product = cosine similarity)
        faiss.normalize_L2(doc_embeddings)
        
        # Add all vectors to the index
        self.index.add(doc_embeddings)
        
        self.is_indexed = True
        logger.info(f"FAISS index built! Total vectors: {self.index.ntotal}")
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Find the most relevant documents for a claim using DPR + FAISS.
        
        Args:
            query: The claim text
            top_k: Number of results to return
            
        Returns:
            List of dicts with 'doc_id', 'text', 'score'
        """
        import faiss
        
        if not self.is_indexed:
            raise RuntimeError("Index not built! Call .build_index() first.")
        
        k = top_k or self.top_k
        
        # Encode the query
        query_embedding = self._encode_queries([query])
        faiss.normalize_L2(query_embedding)
        
        # Search FAISS index
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # FAISS returns -1 for missing results
                results.append({
                    "doc_id": self.doc_ids[idx],
                    "text": self.documents[idx],
                    "score": float(score),
                    "retriever": "dpr"
                })
        
        logger.debug(f"DPR retrieved {len(results)} documents for: '{query[:50]}...'")
        return results
    
    def batch_retrieve(self, queries: List[str], top_k: Optional[int] = None) -> List[List[Dict]]:
        """Retrieve documents for multiple queries at once."""
        import faiss
        
        if not self.is_indexed:
            raise RuntimeError("Index not built! Call .build_index() first.")
        
        k = top_k or self.top_k
        
        # Encode all queries at once
        query_embeddings = self._encode_queries(queries)
        faiss.normalize_L2(query_embeddings)
        
        # Search for all queries at once
        scores, indices = self.index.search(query_embeddings, k)
        
        all_results = []
        for i in range(len(queries)):
            results = []
            for score, idx in zip(scores[i], indices[i]):
                if idx >= 0:
                    results.append({
                        "doc_id": self.doc_ids[idx],
                        "text": self.documents[idx],
                        "score": float(score),
                        "retriever": "dpr"
                    })
            all_results.append(results)
        
        return all_results
    
    def save_index(self, path: Optional[Path] = None) -> None:
        """Save FAISS index + metadata to disk."""
        import faiss
        import pickle
        
        save_dir = path or INDEX_DIR
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(Path(save_dir) / "faiss_index.bin"))
        
        # Save metadata (documents + doc_ids)
        metadata = {
            "documents": self.documents,
            "doc_ids": self.doc_ids,
        }
        with open(Path(save_dir) / "dpr_metadata.pkl", "wb") as f:
            pickle.dump(metadata, f)
        
        logger.info(f"FAISS index saved to {save_dir}")
    
    def load_index(self, path: Optional[Path] = None) -> None:
        """Load a previously saved FAISS index."""
        import faiss
        import pickle
        
        load_dir = path or INDEX_DIR
        
        # Load FAISS index
        self.index = faiss.read_index(str(Path(load_dir) / "faiss_index.bin"))
        
        # Load metadata
        with open(Path(load_dir) / "dpr_metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
        
        self.documents = metadata["documents"]
        self.doc_ids = metadata["doc_ids"]
        self.is_indexed = True
        
        logger.info(f"FAISS index loaded. {self.index.ntotal} vectors, {len(self.documents)} docs.")
