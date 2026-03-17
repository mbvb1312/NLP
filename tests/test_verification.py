"""
Tests for the NLI Verifier and Fact Verification Pipeline.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evidence.chain_builder import EvidenceChain, EvidenceNode
from src.verification.nli_verifier import NliVerifier
from src.config import VERDICT_LABELS


class TestNliVerifier:
    """Tests for the NLI verifier (using mocked model)."""
    
    @pytest.fixture
    def mock_verifier(self):
        """Create a verifier with mocked model to avoid downloading weights."""
        verifier = NliVerifier.__new__(NliVerifier)
        verifier.model_name = "test-model"
        verifier.confidence_threshold = 0.6
        verifier.model = MagicMock()
        verifier.tokenizer = MagicMock()
        verifier.device = "cpu"
        verifier.label_map = {0: "SUPPORTS", 1: "NOT ENOUGH INFO", 2: "REFUTES"}
        verifier.label_map_reverse = {"SUPPORTS": 0, "NOT ENOUGH INFO": 1, "REFUTES": 2}
        verifier._model_loaded = True
        return verifier
    
    def test_verdict_labels_correct(self):
        """Should have exactly 3 verdict labels."""
        assert len(VERDICT_LABELS) == 3
        assert "SUPPORTS" in VERDICT_LABELS
        assert "REFUTES" in VERDICT_LABELS
        assert "NOT ENOUGH INFO" in VERDICT_LABELS
    
    def test_verify_empty_chain(self, mock_verifier):
        """Empty evidence chain should return NOT ENOUGH INFO."""
        chain = EvidenceChain(claim="Test claim")
        result = mock_verifier.verify_with_chain(chain)
        
        assert result["verdict"] == "NOT ENOUGH INFO"
        assert result["confidence"] == 0.0
        assert "No evidence" in result["explanation"]
    
    def test_evidence_chain_to_dict(self):
        """Evidence chain should serialize correctly."""
        chain = EvidenceChain(claim="Paris is in France")
        chain.add_node(EvidenceNode(
            doc_id="wiki_paris",
            text="Paris is the capital of France.",
            score=0.95,
            hop=1,
            query_used="Paris France"
        ))
        chain.add_node(EvidenceNode(
            doc_id="wiki_france",
            text="France is a country in Western Europe.",
            score=0.82,
            hop=2,
            query_used="France country"
        ))
        
        d = chain.to_dict()
        assert d["claim"] == "Paris is in France"
        assert d["chain_length"] == 2
        assert len(d["evidence_chain"]) == 2
        assert d["evidence_chain"][0]["hop"] == 1
        assert d["evidence_chain"][1]["hop"] == 2
    
    def test_chain_combined_evidence(self):
        """Combined evidence should concatenate all texts."""
        chain = EvidenceChain(claim="test")
        chain.add_node(EvidenceNode("1", "First piece.", 0.9, 1, "q1"))
        chain.add_node(EvidenceNode("2", "Second piece.", 0.8, 2, "q2"))
        
        combined = chain.combined_evidence
        assert "First piece." in combined
        assert "Second piece." in combined


class TestFactVerificationPipeline:
    """Tests for the end-to-end pipeline."""
    
    def test_pipeline_import(self):
        """Pipeline should be importable."""
        from src.verification.pipeline import FactVerificationPipeline
        assert FactVerificationPipeline is not None
    
    def test_pipeline_not_ready_without_setup(self):
        """Pipeline should not be ready without calling setup."""
        from src.verification.pipeline import FactVerificationPipeline
        pipeline = FactVerificationPipeline(use_wikipedia=False, use_dpr=False)
        assert not pipeline.is_ready
    
    def test_pipeline_with_local_corpus(self):
        """Pipeline should work with a local corpus (TF-IDF only, no NLI)."""
        from src.verification.pipeline import FactVerificationPipeline
        
        pipeline = FactVerificationPipeline(use_wikipedia=False, use_dpr=False)
        
        # Setup with tiny corpus
        docs = [
            "The Eiffel Tower is in Paris, France.",
            "Paris is the capital of France.",
        ]
        pipeline.setup(documents=docs, doc_ids=["d1", "d2"])
        
        # Pipeline should be ready
        assert pipeline.is_ready
        
        # Chain builder should find evidence
        chain = pipeline.local_chain_builder.build_chain("Eiffel Tower Paris")
        assert chain.length >= 1


class TestAPIModels:
    """Test API request/response models."""
    
    def test_claim_request_validation(self):
        """ClaimRequest should require minimum 5 characters."""
        from src.api.main import ClaimRequest
        
        # Valid claim
        req = ClaimRequest(claim="The Eiffel Tower is in Paris")
        assert req.claim == "The Eiffel Tower is in Paris"
        assert req.top_k == 10
        assert req.max_hops == 3
    
    def test_verification_response_model(self):
        """VerificationResponse should accept all required fields."""
        from src.api.main import VerificationResponse
        
        resp = VerificationResponse(
            claim="Test claim",
            verdict="SUPPORTS",
            confidence=0.95,
            probabilities={"SUPPORTS": 0.95, "REFUTES": 0.03, "NOT ENOUGH INFO": 0.02},
            evidence_chain={"claim": "Test", "evidence_chain": [], "chain_length": 0},
            explanation="Test explanation",
            processing_time_ms=123.45,
        )
        assert resp.verdict == "SUPPORTS"
        assert resp.confidence == 0.95
