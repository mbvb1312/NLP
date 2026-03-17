"""
Tests for the evidence chain builder.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.tfidf_retriever import TfidfRetriever
from src.evidence.chain_builder import EvidenceChain, EvidenceNode, EvidenceChainBuilder


class TestEvidenceChain:
    """Tests for the EvidenceChain data class."""
    
    def test_empty_chain(self):
        chain = EvidenceChain(claim="test claim")
        assert chain.length == 0
        assert chain.evidence_texts == []
    
    def test_add_node(self):
        chain = EvidenceChain(claim="test")
        node = EvidenceNode(
            doc_id="1", text="evidence text",
            score=0.9, hop=1, query_used="test"
        )
        chain.add_node(node)
        assert chain.length == 1
        assert chain.evidence_texts == ["evidence text"]
    
    def test_combined_evidence(self):
        chain = EvidenceChain(claim="test")
        chain.add_node(EvidenceNode("1", "first evidence", 0.9, 1, "q1"))
        chain.add_node(EvidenceNode("2", "second evidence", 0.8, 2, "q2"))
        assert chain.combined_evidence == "first evidence second evidence"
    
    def test_to_dict(self):
        chain = EvidenceChain(claim="test claim")
        chain.add_node(EvidenceNode("1", "evidence", 0.9, 1, "query"))
        d = chain.to_dict()
        assert d["claim"] == "test claim"
        assert d["chain_length"] == 1


class TestEvidenceChainBuilder:
    """Tests for the multi-hop evidence chain builder."""
    
    @pytest.fixture
    def retriever(self):
        docs = [
            "James Cameron directed the film Titanic in 1997.",
            "James Cameron also directed Avatar in 2009.",
            "Titanic won the Academy Award for Best Picture.",
            "The Eiffel Tower is in Paris, France.",
            "Avatar became the highest-grossing film worldwide.",
        ]
        r = TfidfRetriever(top_k=3)
        r.fit(docs, doc_ids=["d1", "d2", "d3", "d4", "d5"])
        return r
    
    def test_build_single_hop_chain(self, retriever):
        builder = EvidenceChainBuilder(retriever, max_hops=1)
        chain = builder.build_chain("James Cameron directed Titanic")
        assert chain.length >= 1
        assert chain.nodes[0].hop == 1
    
    def test_build_multi_hop_chain(self, retriever):
        builder = EvidenceChainBuilder(retriever, max_hops=3, similarity_threshold=0.01)
        chain = builder.build_chain("The director of Titanic also made Avatar")
        assert chain.length >= 1  # Should find at least 1 hop
    
    def test_chain_stops_when_no_new_docs(self, retriever):
        builder = EvidenceChainBuilder(retriever, max_hops=10, top_k_per_hop=2)
        chain = builder.build_chain("Cameron directed films")
        assert chain.length <= len(retriever.documents)  # Can't exceed corpus size
