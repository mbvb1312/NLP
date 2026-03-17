"""
Quick Demo Script — Test the Full Pipeline
=============================================
Run this to verify everything works end-to-end.

This uses a small demo corpus (15 Wikipedia paragraphs)
so it runs fast on CPU without any downloads.

Usage:
    python scripts/demo.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.verification.pipeline import FactVerificationPipeline
from src.data.data_loader import _get_sample_corpus


def main():
    print("=" * 60)
    print("  Fact Verification System — Quick Demo")
    print("=" * 60)
    
    # Check if torch is available
    try:
        import torch
        has_torch = True
        print(f"\n🔥 PyTorch available! Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    except ImportError:
        has_torch = False
        print("\n⚠️  PyTorch not installed — running retrieval + chaining demo only.")
        print("   Install torch for full verification: pip install torch transformers")
    
    # Step 1: Load demo corpus
    print("\n📚 Loading demo corpus...")
    corpus = _get_sample_corpus()
    print(f"   Loaded {len(corpus)} documents")
    
    # Step 2: Initialize pipeline (TF-IDF only — works on any CPU)
    print("\n🔧 Initializing pipeline (TF-IDF mode, max 3 hops)...")
    pipeline = FactVerificationPipeline(use_dpr=False, max_hops=3)
    pipeline.setup(
        documents=[doc["text"] for doc in corpus],
        doc_ids=[doc["id"] for doc in corpus]
    )
    print("   Pipeline ready!")
    
    # Step 3: Test claims
    test_claims = [
        "The Eiffel Tower is located in Paris.",
        "Barack Obama was born in Kenya.",
        "Albert Einstein won the Nobel Prize for the photoelectric effect.",
        "The Moon is made of cheese.",
        "James Cameron directed both Titanic and Avatar.",
        "Python programming language was created by Guido van Rossum.",
        "London is the capital of France.",
        "Earth is the third planet from the Sun.",
    ]
    
    print("\n" + "=" * 60)
    print("  VERIFICATION RESULTS")
    print("=" * 60)
    
    for claim in test_claims:
        print(f"\n📋 Claim: \"{claim}\"")
        
        if has_torch:
            # Full pipeline: retrieval + chaining + NLI verification
            result = pipeline.verify(claim)
            verdict = result["verdict"]
            confidence = result["confidence"]
            chain_len = result["evidence_chain"]["chain_length"]
            chain_data = result["evidence_chain"]["evidence_chain"]
        else:
            # Partial pipeline: retrieval + chaining only
            chain = pipeline.chain_builder.build_chain(claim)
            verdict = "[NLI unavailable — install torch]"
            confidence = 0.0
            chain_len = chain.length
            chain_data = chain.to_dict()["evidence_chain"]
        
        # Color-coded verdicts
        if verdict == "SUPPORTS":
            icon = "✅"
        elif verdict == "REFUTES":
            icon = "❌"
        elif "unavailable" in verdict:
            icon = "⏳"
        else:
            icon = "❓"
        
        print(f"   {icon} Verdict: {verdict} (confidence: {confidence:.2f})")
        print(f"   📎 Evidence chain: {chain_len} hop(s)")
        
        # Show evidence
        for node in chain_data:
            text_preview = node["text"][:80] + "..." if len(node["text"]) > 80 else node["text"]
            query_preview = node.get("query_used", "?")[:50]
            print(f"      Hop {node['hop']}: [score={node['score']:.3f}] \"{text_preview}\"")
            print(f"             Query: \"{query_preview}\"")
    
    print("\n" + "=" * 60)
    print("  Demo complete! 🎉")
    print("=" * 60)
    if not has_torch:
        print("\n⏭️  NEXT STEP FOR YOU:")
        print("   Install PyTorch + Transformers to enable NLI verification:")
        print("   pip install torch transformers")
        print("   Then re-run this demo for full results!")
    print("\nOther next steps:")
    print("  1. Run the API: uvicorn src.api.main:app --reload")
    print("  2. Open docs: http://localhost:8000/docs")
    print("  3. Download real FEVER data for better results!")


if __name__ == "__main__":
    main()
