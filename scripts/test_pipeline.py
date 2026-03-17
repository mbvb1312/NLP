"""
Quick end-to-end test of the full pipeline with real-world claims.
Uses Wikipedia for evidence + DeBERTa for verification.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.verification.pipeline import FactVerificationPipeline

# Initialize pipeline with Wikipedia
print("=" * 70)
print("  FACT VERIFICATION — FULL PIPELINE TEST")
print("  Wikipedia Retrieval + DeBERTa-v3 NLI")
print("=" * 70)

pipeline = FactVerificationPipeline(use_wikipedia=True)
pipeline.setup_wikipedia()
print("\n  Pipeline ready!\n")

# Real-world test claims
test_claims = [
    # TRUE claims
    "The Eiffel Tower is located in Paris, France.",
    "Donald Trump is a president of the United States.",
    "Python is a programming language.",
    "Vijay is an Indian actor.",
    
    # FALSE claims
    "The Eiffel Tower is located in London, England.",
    "Albert Einstein invented the telephone.",
    "Python was created by Bill Gates.",
    
    # TRICKY / NOT ENOUGH INFO
    "Vijay and Trisha are in a relationship.",
    "The Earth is flat.",
]

for claim in test_claims:
    print(f"\n{'─' * 70}")
    print(f"  CLAIM: {claim}")
    print(f"{'─' * 70}")
    
    try:
        result = pipeline.verify(claim)
        
        verdict = result["verdict"]
        confidence = result["confidence"]
        
        # Color-code verdict
        if verdict == "SUPPORTS":
            icon = "✅"
        elif verdict == "REFUTES":
            icon = "❌"
        else:
            icon = "❓"
        
        print(f"  {icon} Verdict:    {verdict}")
        print(f"     Confidence: {confidence:.2%}")
        
        # Show probabilities
        probs = result.get("probabilities", {})
        if probs:
            print(f"     Probs:      S={probs.get('SUPPORTS',0):.3f}  "
                  f"R={probs.get('REFUTES',0):.3f}  "
                  f"N={probs.get('NOT ENOUGH INFO',0):.3f}")
        
        # Show evidence used
        chain = result.get("evidence_chain", {})
        evidence_pieces = chain.get("evidence_chain", [])
        for ev in evidence_pieces[:2]:  # Show max 2 pieces
            print(f"     Evidence (hop {ev['hop']}): {ev['text'][:120]}...")
    
    except Exception as e:
        print(f"  ERROR: {e}")

print(f"\n{'=' * 70}")
print("  TEST COMPLETE")
print(f"{'=' * 70}")
