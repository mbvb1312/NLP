"""
NLI Verifier (Natural Language Inference)
==========================================
Takes a claim + evidence and determines if the evidence
SUPPORTS, REFUTES, or provides NOT ENOUGH INFO about the claim.

HOW NLI WORKS:
NLI is a well-studied task in NLP. Given two sentences:
  - Premise (evidence): "The Eiffel Tower is located in Paris, France"
  - Hypothesis (claim): "The Eiffel Tower is in Germany"

The model outputs:
  - Entailment (SUPPORTS): premise proves the hypothesis → NO
  - Contradiction (REFUTES): premise disproves the hypothesis → YES!
  - Neutral (NOT ENOUGH INFO): premise doesn't say enough → NO

MODEL USED:
We use RoBERTa-large-MNLI, which is:
  - RoBERTa: An improved version of BERT (big pre-trained language model)
  - Trained on MNLI: Multi-Genre NLI dataset (433K sentence pairs)
  - Already understands entailment/contradiction/neutral
  - We may fine-tune it further on FEVER data for better accuracy
"""

from typing import List, Dict, Tuple, Optional

import numpy as np
from loguru import logger

# torch is imported lazily when needed
torch = None

from src.config import NLI_MODEL_NAME, TRAINING_BASE_MODEL, VERDICT_LABELS, CONFIDENCE_THRESHOLD
from src.evidence.chain_builder import EvidenceChain


class NliVerifier:
    """
    Uses a pre-trained NLI model to verify claims against evidence.
    
    Pipeline:
    1. Takes a claim and evidence chain
    2. Formats them as NLI input: [CLS] evidence [SEP] claim [SEP]
    3. Model outputs probabilities for 3 classes
    4. Maps NLI labels to fact-checking labels:
       - Entailment → SUPPORTS
       - Contradiction → REFUTES
       - Neutral → NOT ENOUGH INFO
    """
    
    # Mapping from NLI model labels to our fact-checking labels
    NLI_TO_VERDICT = {
        "ENTAILMENT": "SUPPORTS",
        "CONTRADICTION": "REFUTES",
        "NEUTRAL": "NOT ENOUGH INFO",
        # Some models use lowercase
        "entailment": "SUPPORTS",
        "contradiction": "REFUTES",
        "neutral": "NOT ENOUGH INFO",
    }
    
    def __init__(
        self,
        model_name: str = TRAINING_BASE_MODEL,  # DeBERTa-v3 (pre-trained on FEVER)
        device: Optional[str] = None,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        calibration_temperature: float = 1.5,
    ):
        """
        Args:
            model_name: HuggingFace model name (e.g., "roberta-large-mnli")
            device: "cuda" or "cpu" (auto-detects if None)
            confidence_threshold: Minimum confidence to assign a verdict
                                  Below this → "NOT ENOUGH INFO"
            calibration_temperature: Temperature scaling for softmax calibration.
                                     >1.0 = softer probabilities (less overconfident)
                                     <1.0 = sharper probabilities (more decisive)
                                     1.0 = no calibration (raw logits)
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.calibration_temperature = calibration_temperature
        
        # Auto-detect CUDA if available
        self._user_device = device
        if device:
            self.device = device
        else:
            import torch as _t
            self.device = "cuda" if _t.cuda.is_available() else "cpu"
        
        # Will be loaded lazily
        self.model = None
        self.tokenizer = None
        self.label_map = {}  # Maps model's label indices to label names
        
    def _load_model(self):
        """Load the NLI model. Called automatically when first needed."""
        global torch
        import torch as _torch
        torch = _torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        if self.model is not None:
            return
        
        logger.info(f"Loading NLI model: {self.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        ).to(self.device)
        self.model.eval()
        
        # Get label mapping from the model config
        # e.g., {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}
        if hasattr(self.model.config, "id2label"):
            self.label_map = self.model.config.id2label
        else:
            # Default mapping for roberta-large-mnli
            self.label_map = {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}
        
        logger.info(f"NLI model loaded. Labels: {self.label_map}")
    
    def verify_claim(
        self,
        claim: str,
        evidence: str,
    ) -> Dict:
        """
        Verify a single claim against evidence text.
        
        Args:
            claim: The claim to verify (e.g., "Paris is in France")
            evidence: The evidence text (e.g., "Paris is the capital city of France")
            
        Returns:
            Dict with 'verdict', 'confidence', 'probabilities'
        """
        self._load_model()
        
        # Tokenize: the NLI model expects [evidence, claim] as input pair
        # The model was trained with premise first, hypothesis second
        inputs = self.tokenizer(
            evidence,                  # Premise (what we know)
            claim,                     # Hypothesis (what we're checking)
            padding=True,
            truncation=True,
            max_length=512,            # RoBERTa max input length
            return_tensors="pt"
        ).to(self.device)
        
        # Get model prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            
            # Apply temperature scaling for calibrated probabilities
            # Temperature > 1.0 → softer (less overconfident) probabilities
            calibrated_logits = logits / self.calibration_temperature
            
            # Convert logits to probabilities using softmax
            # softmax makes all values between 0-1 and sum to 1
            probabilities = torch.softmax(calibrated_logits, dim=-1).cpu().numpy()[0]
        
        # Get predicted class
        predicted_idx = int(np.argmax(probabilities))
        predicted_label = self.label_map[predicted_idx]
        confidence = float(probabilities[predicted_idx])
        
        # Map NLI label to verdict
        verdict = self.NLI_TO_VERDICT.get(predicted_label, "NOT ENOUGH INFO")
        
        # If confidence is too low, default to NOT ENOUGH INFO
        if confidence < self.confidence_threshold:
            verdict = "NOT ENOUGH INFO"
        
        # Build probability dict for all labels
        prob_dict = {}
        for idx, label in self.label_map.items():
            mapped_label = self.NLI_TO_VERDICT.get(label, label)
            prob_dict[mapped_label] = round(float(probabilities[idx]), 4)
        
        return {
            "verdict": verdict,
            "confidence": round(confidence, 4),
            "probabilities": prob_dict,
        }
    
    def verify_with_chain(self, chain: EvidenceChain) -> Dict:
        """
        Verify a claim using an evidence chain with INTELLIGENT SYNTHESIS.
        
        Architecture:
        1. SYNTHESIZE: Extract relevant sentences, cross-reference entities,
           decompose claim into sub-claims
        2. Verify claim against SYNTHESIZED evidence (focused, cross-referenced)
        3. Verify each SUB-CLAIM for multi-angle reasoning
        4. Combine results using weighted voting
        
        This replaces the old approach of just concatenating raw paragraphs.
        """
        self._load_model()
        
        if chain.length == 0:
            return {
                "verdict": "NOT ENOUGH INFO",
                "confidence": 0.0,
                "probabilities": {"SUPPORTS": 0.0, "REFUTES": 0.0, "NOT ENOUGH INFO": 1.0},
                "evidence_chain": chain.to_dict(),
                "explanation": "No evidence found for this claim."
            }
        
        # === STEP 1: SYNTHESIZE EVIDENCE (the key architectural change) ===
        from src.evidence.synthesizer import EvidenceSynthesizer
        synthesizer = EvidenceSynthesizer()
        synthesis = synthesizer.synthesize(chain.claim, chain)
        
        logger.info(
            f"Evidence synthesis: {len(synthesis.sub_claims)} sub-claims, "
            f"focused evidence: {len(synthesis.focused_evidence)} chars"
        )
        
        # === STEP 2: Verify against SYNTHESIZED evidence ===
        # This is the PRIMARY signal — focused, cross-referenced evidence
        synthesized_result = self.verify_claim(
            chain.claim, synthesis.focused_evidence
        )
        
        # === STEP 3: Verify each SUB-CLAIM separately ===
        # This gives multi-angle reasoning on complex claims
        sub_claim_results = []
        for sc in synthesis.sub_claims:
            # Use the best matching evidence for this sub-claim
            sc_evidence = synthesis.sub_claim_evidence.get(sc, "")
            if sc_evidence and len(sc_evidence) > 20:
                sc_result = self.verify_claim(sc, sc_evidence)
                sc_result["sub_claim"] = sc
                sub_claim_results.append(sc_result)
        
        # === STEP 4: Also verify against raw combined (as a fallback signal) ===
        individual_results = []
        for node in chain.nodes:
            result = self.verify_claim(chain.claim, node.text)
            result["doc_id"] = node.doc_id
            result["hop"] = node.hop
            individual_results.append(result)
        
        # === STEP 5: INTELLIGENT VOTING ===
        # Combine: synthesized (primary) + sub-claims + individual results
        final_verdict, final_confidence, final_probs = self._intelligent_voting(
            synthesized_result, sub_claim_results, individual_results
        )
        
        # Build explanation
        explanation = self._build_explanation(
            chain.claim, final_verdict, individual_results, chain
        )
        
        # Add synthesis info to explanation
        if synthesis.sub_claims and len(synthesis.sub_claims) > 1:
            explanation += "\n\nSub-claim Analysis:"
            for sc_result in sub_claim_results:
                sc = sc_result.get("sub_claim", "")
                sc_verdict = sc_result["verdict"]
                sc_conf = sc_result["confidence"]
                explanation += f"\n  \"{sc}\" → {sc_verdict} ({sc_conf:.0%})"
        
        return {
            "verdict": final_verdict,
            "confidence": final_confidence,
            "probabilities": final_probs,
            "evidence_chain": chain.to_dict(),
            "individual_results": individual_results,
            "combined_result": synthesized_result,
            "sub_claim_results": sub_claim_results,
            "explanation": explanation,
        }
    
    def _intelligent_voting(
        self,
        synthesized_result: Dict,
        sub_claim_results: List[Dict],
        individual_results: List[Dict],
    ) -> Tuple[str, float, Dict]:
        """
        Intelligent voting that combines multiple evidence analysis layers.
        
        Priority order:
          1. SYNTHESIZED evidence (focused, cross-referenced) — highest trust
          2. SUB-CLAIM consensus (multi-angle verification) — supporting signal
          3. INDIVIDUAL per-document results — fallback/tiebreaker
        
        Returns: (verdict, confidence, probabilities)
        """
        synth_verdict = synthesized_result["verdict"]
        synth_conf = synthesized_result["confidence"]
        synth_probs = synthesized_result["probabilities"]
        
        # If synthesized evidence is very confident, trust it
        if synth_conf > 0.85:
            return synth_verdict, round(synth_conf, 4), synth_probs
        
        # Check sub-claim consensus
        if sub_claim_results:
            sc_verdicts = [r["verdict"] for r in sub_claim_results]
            supports_count = sc_verdicts.count("SUPPORTS")
            refutes_count = sc_verdicts.count("REFUTES")
            total_sc = len(sc_verdicts)
            
            # If majority of sub-claims agree → use their consensus
            if total_sc > 0:
                if supports_count / total_sc > 0.5:
                    # Sub-claims mostly support → boost synthesized if it also supports
                    if synth_verdict == "SUPPORTS":
                        boosted_conf = min(0.95, synth_conf + 0.1)
                        return "SUPPORTS", round(boosted_conf, 4), synth_probs
                    elif synth_verdict == "NOT ENOUGH INFO" and synth_conf < 0.7:
                        # Synthesized was unsure but sub-claims support → SUPPORTS
                        avg_sc_conf = sum(
                            r["confidence"] for r in sub_claim_results 
                            if r["verdict"] == "SUPPORTS"
                        ) / max(supports_count, 1)
                        return "SUPPORTS", round(avg_sc_conf, 4), synth_probs
                
                elif refutes_count / total_sc > 0.5:
                    if synth_verdict == "REFUTES":
                        boosted_conf = min(0.95, synth_conf + 0.1)
                        return "REFUTES", round(boosted_conf, 4), synth_probs
                    elif synth_verdict == "NOT ENOUGH INFO" and synth_conf < 0.7:
                        avg_sc_conf = sum(
                            r["confidence"] for r in sub_claim_results 
                            if r["verdict"] == "REFUTES"
                        ) / max(refutes_count, 1)
                        return "REFUTES", round(avg_sc_conf, 4), synth_probs
        
        # Fallback: weighted combination of all signals
        vote_scores = {"SUPPORTS": 0.0, "REFUTES": 0.0, "NOT ENOUGH INFO": 0.0}
        
        # Synthesized evidence: 4x weight (primary)
        for label, prob in synth_probs.items():
            vote_scores[label] += prob * 4.0
        
        # Sub-claim results: 2x weight each
        for result in sub_claim_results:
            for label, prob in result["probabilities"].items():
                vote_scores[label] += prob * 2.0
        
        # Individual results: 1x weight each
        for result in individual_results:
            for label, prob in result["probabilities"].items():
                vote_scores[label] += prob * 1.0
        
        # Normalize
        total = sum(vote_scores.values())
        if total > 0:
            for label in vote_scores:
                vote_scores[label] /= total
        
        final_verdict = max(vote_scores, key=vote_scores.get)
        final_confidence = vote_scores[final_verdict]
        
        return final_verdict, round(final_confidence, 4), synth_probs
    
    def _build_explanation(
        self,
        claim: str,
        verdict: str,
        individual_results: List[Dict],
        chain: EvidenceChain
    ) -> str:
        """
        Build a human-readable explanation of the verification result.
        
        Example:
        "The claim 'Einstein won Nobel Prize for relativity' is REFUTED.
         Evidence 1 (hop 1): 'Einstein won Nobel Prize in 1921' → SUPPORTS
         Evidence 2 (hop 2): 'Prize was for photoelectric effect' → REFUTES
         The evidence chain shows the Nobel Prize was for photoelectric effect, 
         not relativity."
        """
        lines = [f"Claim: \"{claim}\"", f"Verdict: {verdict}", ""]
        lines.append("Evidence Chain:")
        
        for i, (node, result) in enumerate(zip(chain.nodes, individual_results)):
            hop_verdict = result["verdict"]
            hop_conf = result["confidence"]
            lines.append(
                f"  Hop {node.hop}: \"{node.text[:100]}...\" "
                f"→ {hop_verdict} (confidence: {hop_conf:.2f})"
            )
        
        return "\n".join(lines)
    
    def batch_verify(
        self,
        claims: List[str],
        evidences: List[str],
        batch_size: int = 16
    ) -> List[Dict]:
        """
        Verify multiple claim-evidence pairs efficiently.
        
        Args:
            claims: List of claims
            evidences: List of evidence texts (same length as claims)
            batch_size: How many to process at once
            
        Returns:
            List of verification results
        """
        self._load_model()
        
        assert len(claims) == len(evidences), "Claims and evidences must be same length!"
        
        all_results = []
        
        for i in range(0, len(claims), batch_size):
            batch_claims = claims[i:i + batch_size]
            batch_evidences = evidences[i:i + batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_evidences,
                batch_claims,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            
            # Process each result
            for j in range(len(batch_claims)):
                probs = probabilities[j]
                predicted_idx = int(np.argmax(probs))
                predicted_label = self.label_map[predicted_idx]
                confidence = float(probs[predicted_idx])
                verdict = self.NLI_TO_VERDICT.get(predicted_label, "NOT ENOUGH INFO")
                
                if confidence < self.confidence_threshold:
                    verdict = "NOT ENOUGH INFO"
                
                prob_dict = {}
                for idx, label in self.label_map.items():
                    mapped = self.NLI_TO_VERDICT.get(label, label)
                    prob_dict[mapped] = round(float(probs[idx]), 4)
                
                all_results.append({
                    "verdict": verdict,
                    "confidence": round(confidence, 4),
                    "probabilities": prob_dict,
                })
        
        return all_results
