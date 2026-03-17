"""
Tests for the retrieval components.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.tfidf_retriever import TfidfRetriever


class TestTfidfRetriever:
    """Tests for TF-IDF retriever."""
    
    @pytest.fixture
    def sample_docs(self):
        return [
            "The Eiffel Tower is located in Paris, France.",
            "Paris is the capital of France.",
            "Barack Obama was born in Honolulu, Hawaii.",
            "Albert Einstein developed the theory of relativity.",
            "Python is a programming language created by Guido van Rossum.",
        ]
    
    @pytest.fixture
    def retriever(self, sample_docs):
        r = TfidfRetriever(top_k=3)
        r.fit(sample_docs)
        return r
    
    def test_fit_creates_matrix(self, retriever):
        """TF-IDF fit should create a document matrix."""
        assert retriever.is_fitted
        assert retriever.tfidf_matrix is not None
        assert retriever.tfidf_matrix.shape[0] == 5  # 5 documents
    
    def test_retrieve_returns_results(self, retriever):
        """Retrieve should return relevant documents."""
        results = retriever.retrieve("Eiffel Tower in Paris")
        assert len(results) > 0
        assert results[0]["score"] > 0
    
    def test_retrieve_relevance(self, retriever):
        """Top result should be the most relevant document."""
        results = retriever.retrieve("Eiffel Tower")
        # The Eiffel Tower document should be the top result
        assert "Eiffel Tower" in results[0]["text"]
    
    def test_retrieve_respects_top_k(self, retriever):
        """Should return at most top_k results."""
        results = retriever.retrieve("France", top_k=2)
        assert len(results) <= 2
    
    def test_batch_retrieve(self, retriever):
        """Batch retrieve should work for multiple queries."""
        queries = ["Eiffel Tower", "Barack Obama", "Python programming"]
        results = retriever.batch_retrieve(queries)
        assert len(results) == 3
        for r in results:
            assert len(r) > 0
    
    def test_unfitted_retriever_raises_error(self):
        """Should raise error if not fitted."""
        r = TfidfRetriever()
        with pytest.raises(RuntimeError):
            r.retrieve("test query")
    
    def test_save_and_load(self, retriever, tmp_path):
        """Should save and load index correctly."""
        save_path = tmp_path / "test_index.pkl"
        retriever.save(save_path)
        
        new_retriever = TfidfRetriever()
        new_retriever.load(save_path)
        
        assert new_retriever.is_fitted
        assert len(new_retriever.documents) == 5
        
        # Results should be the same
        original = retriever.retrieve("Eiffel Tower")
        loaded = new_retriever.retrieve("Eiffel Tower")
        assert original[0]["text"] == loaded[0]["text"]
