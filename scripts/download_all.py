"""
MASTER DOWNLOAD SCRIPT
=======================
Downloads ALL datasets and models needed for the project.
Run this ONCE — it will take 20-40 minutes depending on your internet.

Usage:
    python scripts/download_all.py

What this downloads:
    1. FEVER dataset         (~1 GB)   — 185K fact-checking claims
    2. HoVer dataset         (~200 MB) — Multi-hop verification claims
    3. VitaminC dataset      (~300 MB) — Contrastive claim pairs
    4. DPR models            (~800 MB) — Dense passage retrieval
    5. Sentence-BERT model   (~400 MB) — Semantic embeddings
    6. Cross-Encoder model   (~400 MB) — Re-ranking model
    
    TOTAL: ~3-4 GB of downloads
"""

import os
import sys
import time
from pathlib import Path

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Create data directories
data_dir = project_root / "data"
raw_dir = data_dir / "raw"
processed_dir = data_dir / "processed"
models_dir = project_root / "models"

for d in [raw_dir, processed_dir, models_dir, 
          raw_dir / "fever", raw_dir / "hover", raw_dir / "vitaminc"]:
    d.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("  MASTER DOWNLOAD — All Datasets & Models")
print("=" * 70)


# =====================================================================
# 1. FEVER DATASET — The main fact-checking benchmark
# =====================================================================
def download_fever():
    print("\n" + "=" * 70)
    print("  [1/6] FEVER Dataset — 185,000 fact-checking claims")
    print("=" * 70)
    
    from datasets import load_dataset
    
    # Try multiple sources in order of preference
    sources = [
        ("fever", "v1.0", "train", "labelled_dev"),
        ("copenlu/fever_gold_evidence", None, "train", "validation"),
        ("pietrolesci/fever", None, "train", "validation"),
        ("jferguson/fever_nli", None, "train", "validation"),
    ]
    
    for dataset_name, config, train_split, dev_split in sources:
        try:
            print(f"  Trying: {dataset_name}...")
            if config:
                train = load_dataset(dataset_name, config, split=train_split)
            else:
                train = load_dataset(dataset_name, split=train_split)
            print(f"  ✅ FEVER train: {len(train)} samples")
            
            # Save train
            train.save_to_disk(str(raw_dir / "fever" / "train"))
            
            # Try dev split
            try:
                if config:
                    dev = load_dataset(dataset_name, config, split=dev_split)
                else:
                    dev = load_dataset(dataset_name, split=dev_split)
                dev.save_to_disk(str(raw_dir / "fever" / "dev"))
                print(f"  ✅ FEVER dev: {len(dev)} samples")
            except Exception:
                print(f"  ⚠️  Dev split not available, using train only")
            
            # Print label distribution
            from collections import Counter
            label_col = "label" if "label" in train.column_names else "gold_label"
            labels = Counter(train[label_col])
            print(f"  Label distribution: {dict(labels)}")
            print(f"  Saved to: {raw_dir / 'fever'}")
            return True
            
        except Exception as e:
            print(f"  ❌ {dataset_name} failed: {e}")
            continue
    
    print("  ❌ All FEVER sources failed.")
    print("  Manual download: https://fever.ai/resources.html")
    return False


# =====================================================================
# 2. HOVER DATASET — Multi-hop verification (THE HARD ONE)
# =====================================================================
def download_hover():
    print("\n" + "=" * 70)
    print("  [2/6] HoVer Dataset — Multi-hop fact verification")
    print("=" * 70)
    
    from datasets import load_dataset
    
    sources = [
        "hover_net/hover",
        "binhna/hover",
        "hover",
    ]
    
    for dataset_name in sources:
        try:
            print(f"  Trying: {dataset_name}...")
            hover = load_dataset(dataset_name, split="train")
            print(f"  ✅ HoVer: {len(hover)} samples")
            hover.save_to_disk(str(raw_dir / "hover" / "train"))
            
            if "num_hops" in hover.column_names:
                from collections import Counter
                hops = Counter(hover["num_hops"])
                print(f"  Hop distribution: {dict(hops)}")
            
            print(f"  Columns: {hover.column_names}")
            return True
            
        except Exception as e:
            print(f"  ❌ {dataset_name} failed: {e}")
            continue
    
    print("  ❌ All HoVer sources failed.")
    print("  This is OK — FEVER + VitaminC are the main ones.")
    print("  HoVer can be downloaded manually later from: https://github.com/hover-nlp/hover")
    return False


# =====================================================================
# 3. VITAMINC DATASET — Contrastive fact verification
# =====================================================================
def download_vitaminc():
    print("\n" + "=" * 70)
    print("  [3/6] VitaminC Dataset — Contrastive claim pairs")
    print("=" * 70)
    
    from datasets import load_dataset
    
    sources = [
        "tals/vitaminc",
        "jferguson/vitaminc",
    ]
    
    for dataset_name in sources:
        try:
            print(f"  Trying: {dataset_name}...")
            train = load_dataset(dataset_name, split="train")
            print(f"  ✅ VitaminC train: {len(train)} samples")
            
            train.save_to_disk(str(raw_dir / "vitaminc" / "train"))
            
            try:
                dev = load_dataset(dataset_name, split="validation")
                dev.save_to_disk(str(raw_dir / "vitaminc" / "dev"))
                print(f"  ✅ VitaminC dev: {len(dev)} samples")
            except Exception:
                print("  ⚠️  Dev split not available")
            
            from collections import Counter
            label_col = "label" if "label" in train.column_names else "gold_label"
            labels = Counter(train[label_col])
            print(f"  Label distribution: {dict(labels)}")
            print(f"  Columns: {train.column_names}")
            return True
            
        except Exception as e:
            print(f"  ❌ {dataset_name} failed: {e}")
            continue
    
    print("  ❌ All VitaminC sources failed.")
    return False


# =====================================================================
# 4. DPR MODELS — Dense Passage Retrieval (semantic search)
# =====================================================================
def download_dpr_models():
    print("\n" + "=" * 70)
    print("  [4/6] DPR Models — Dense Passage Retrieval (~800MB)")
    print("=" * 70)
    
    try:
        from transformers import DPRQuestionEncoder, DPRContextEncoder, AutoTokenizer
        
        q_model_name = "facebook/dpr-question_encoder-single-nqa-base"
        c_model_name = "facebook/dpr-ctx_encoder-single-nqa-base"
        
        print(f"  Downloading question encoder: {q_model_name}")
        q_tok = AutoTokenizer.from_pretrained(q_model_name)
        q_model = DPRQuestionEncoder.from_pretrained(q_model_name)
        print(f"  ✅ Question encoder downloaded")
        
        print(f"  Downloading context encoder: {c_model_name}")
        c_tok = AutoTokenizer.from_pretrained(c_model_name)
        c_model = DPRContextEncoder.from_pretrained(c_model_name)
        print(f"  ✅ Context encoder downloaded")
        
        # Save locally for fast loading
        q_save = models_dir / "dpr-question-encoder"
        c_save = models_dir / "dpr-context-encoder"
        q_model.save_pretrained(str(q_save))
        q_tok.save_pretrained(str(q_save))
        c_model.save_pretrained(str(c_save))
        c_tok.save_pretrained(str(c_save))
        print(f"  Saved to: {models_dir}")
        return True
        
    except Exception as e:
        print(f"  ❌ DPR download failed: {e}")
        return False


# =====================================================================
# 5. SENTENCE-BERT — Semantic embeddings for better retrieval
# =====================================================================
def download_sentence_bert():
    print("\n" + "=" * 70)
    print("  [5/6] Sentence-BERT — Semantic Embeddings (~400MB)")
    print("=" * 70)
    
    try:
        from sentence_transformers import SentenceTransformer
        
        model_name = "all-MiniLM-L6-v2"
        print(f"  Downloading: {model_name}")
        model = SentenceTransformer(model_name)
        
        # Quick test
        test_emb = model.encode(["This is a test sentence."])
        print(f"  ✅ Sentence-BERT loaded. Embedding dim: {test_emb.shape[1]}")
        
        save_path = models_dir / "sentence-bert"
        model.save(str(save_path))
        print(f"  Saved to: {save_path}")
        return True
        
    except Exception as e:
        print(f"  ❌ Sentence-BERT download failed: {e}")
        return False


# =====================================================================
# 6. CROSS-ENCODER — Re-ranking model for precision
# =====================================================================
def download_cross_encoder():
    print("\n" + "=" * 70)
    print("  [6/6] Cross-Encoder — Re-ranking Model (~400MB)")
    print("=" * 70)
    
    try:
        from sentence_transformers import CrossEncoder
        
        model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        print(f"  Downloading: {model_name}")
        model = CrossEncoder(model_name)
        
        # Quick test
        scores = model.predict([("query", "relevant document")])
        print(f"  ✅ Cross-Encoder loaded. Test score: {scores[0]:.4f}")
        
        save_path = models_dir / "cross-encoder"
        model.save(str(save_path))
        print(f"  Saved to: {save_path}")
        return True
        
    except Exception as e:
        print(f"  ❌ Cross-Encoder download failed: {e}")
        return False


# =====================================================================
# RUN ALL DOWNLOADS
# =====================================================================
if __name__ == "__main__":
    start = time.time()
    
    results = {}
    
    # Download everything
    results["FEVER"] = download_fever()
    results["HoVer"] = download_hover()
    results["VitaminC"] = download_vitaminc()
    results["DPR Models"] = download_dpr_models()
    results["Sentence-BERT"] = download_sentence_bert()
    results["Cross-Encoder"] = download_cross_encoder()
    
    elapsed = time.time() - start
    
    # Final summary
    print("\n" + "=" * 70)
    print("  DOWNLOAD SUMMARY")
    print("=" * 70)
    
    for name, success in results.items():
        icon = "✅" if success else "❌"
        print(f"  {icon} {name}")
    
    success_count = sum(1 for v in results.values() if v)
    total_count = len(results)
    
    print(f"\n  {success_count}/{total_count} successful")
    print(f"  Total time: {elapsed/60:.1f} minutes")
    
    if success_count < total_count:
        print("\n  ⚠️  Some downloads failed. Check errors above.")
        print("  You can re-run this script — it won't re-download what's cached.")
    else:
        print("\n  🎉 All downloads complete! You're ready for Phase 2.")
    
    print("=" * 70)
