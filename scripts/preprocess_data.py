"""
PREPROCESS DATASETS
====================
Converts raw downloaded datasets into the format our pipeline needs.
Run this AFTER download_all.py completes.

Usage:
    python scripts/preprocess_data.py
"""

import sys
import json
import random
from pathlib import Path
from collections import Counter

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from datasets import load_from_disk, load_dataset

raw_dir = project_root / "data" / "raw"
processed_dir = project_root / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)


def process_fever():
    """Convert FEVER into our training format: (claim, evidence, label)."""
    print("\n📋 Processing FEVER dataset...")
    
    train_path = raw_dir / "fever" / "train"
    dev_path = raw_dir / "fever" / "dev"
    
    if not train_path.exists():
        print("  ❌ FEVER not found. Run download_all.py first.")
        return
    
    train = load_from_disk(str(train_path))
    print(f"  Train samples: {len(train)}")
    
    # Map numeric labels → text
    label_map = {0: "SUPPORTS", 1: "REFUTES", 2: "NOT ENOUGH INFO"}
    
    processed_train = []
    for item in train:
        label = item.get("label", 2)
        if isinstance(label, int):
            label = label_map.get(label, "NOT ENOUGH INFO")
        
        processed_train.append({
            "claim": item["claim"],
            "label": label,
            "evidence_ids": item.get("evidence", []),
        })
    
    # Print stats
    labels = Counter(p["label"] for p in processed_train)
    print(f"  Labels: {dict(labels)}")
    
    # Save
    with open(processed_dir / "fever_train.json", "w", encoding="utf-8") as f:
        json.dump(processed_train, f, indent=2)
    
    # Process dev if available
    if dev_path.exists():
        dev = load_from_disk(str(dev_path))
        processed_dev = []
        for item in dev:
            label = item.get("label", 2)
            if isinstance(label, int):
                label = label_map.get(label, "NOT ENOUGH INFO")
            processed_dev.append({
                "claim": item["claim"],
                "label": label,
                "evidence_ids": item.get("evidence", []),
            })
        with open(processed_dir / "fever_dev.json", "w", encoding="utf-8") as f:
            json.dump(processed_dev, f, indent=2)
        print(f"  Dev samples: {len(processed_dev)}")
    
    print(f"  ✅ Saved to {processed_dir / 'fever_train.json'}")


def process_hover():
    """Convert HoVer into multi-hop training format."""
    print("\n📋 Processing HoVer dataset...")
    
    hover_path = raw_dir / "hover" / "train"
    if not hover_path.exists():
        print("  ❌ HoVer not found. Run download_all.py first.")
        return
    
    hover = load_from_disk(str(hover_path))
    print(f"  Total samples: {len(hover)}")
    
    processed = []
    for item in hover:
        processed.append({
            "claim": item["claim"],
            "label": item.get("label", ""),
            "supporting_facts": item.get("supporting_facts", []),
            "num_hops": item.get("num_hops", 1),
        })
    
    hops = Counter(p["num_hops"] for p in processed)
    print(f"  Hop distribution: {dict(hops)}")
    
    with open(processed_dir / "hover_train.json", "w", encoding="utf-8") as f:
        json.dump(processed, f, indent=2)
    
    print(f"  ✅ Saved to {processed_dir / 'hover_train.json'}")


def process_vitaminc():
    """Convert VitaminC into contrastive NLI pairs."""
    print("\n📋 Processing VitaminC dataset...")
    
    vc_path = raw_dir / "vitaminc" / "train"
    if not vc_path.exists():
        print("  ❌ VitaminC not found. Run download_all.py first.")
        return
    
    vc = load_from_disk(str(vc_path))
    print(f"  Total samples: {len(vc)}")
    
    label_map = {0: "SUPPORTS", 1: "REFUTES", 2: "NOT ENOUGH INFO"}
    
    processed = []
    for item in vc:
        label = item.get("label", 2)
        if isinstance(label, int):
            label = label_map.get(label, "NOT ENOUGH INFO")
        
        processed.append({
            "claim": item["claim"],
            "evidence": item.get("evidence", ""),
            "label": label,
        })
    
    labels = Counter(p["label"] for p in processed)
    print(f"  Labels: {dict(labels)}")
    
    with open(processed_dir / "vitaminc_train.json", "w", encoding="utf-8") as f:
        json.dump(processed, f, indent=2)
    
    print(f"  ✅ Saved to {processed_dir / 'vitaminc_train.json'}")


def create_combined_nli_dataset():
    """
    Combine FEVER + VitaminC into a SINGLE training set for NLI fine-tuning.
    This is what we'll actually train on.
    """
    print("\n📋 Creating combined NLI training dataset...")
    
    combined = []
    
    # Add FEVER (claims without evidence text — we'll pair with retrieved evidence)
    fever_path = processed_dir / "fever_train.json"
    if fever_path.exists():
        with open(fever_path, "r") as f:
            fever = json.load(f)
        for item in fever:
            if item["label"] in ["SUPPORTS", "REFUTES"]:
                combined.append({
                    "claim": item["claim"],
                    "label": item["label"],
                    "source": "fever",
                })
        print(f"  Added {len(combined)} FEVER samples (SUPPORTS + REFUTES only)")
    
    # Add VitaminC (has evidence text — perfect for NLI)
    vc_path = processed_dir / "vitaminc_train.json"
    vc_count = 0
    if vc_path.exists():
        with open(vc_path, "r") as f:
            vc = json.load(f)
        for item in vc:
            if item.get("evidence") and item["label"] in ["SUPPORTS", "REFUTES"]:
                combined.append({
                    "claim": item["claim"],
                    "evidence": item["evidence"],
                    "label": item["label"],
                    "source": "vitaminc",
                })
                vc_count += 1
        print(f"  Added {vc_count} VitaminC samples")
    
    random.shuffle(combined)
    
    # Split 90/10
    split_idx = int(len(combined) * 0.9)
    train_set = combined[:split_idx]
    val_set = combined[split_idx:]
    
    with open(processed_dir / "nli_train_combined.json", "w", encoding="utf-8") as f:
        json.dump(train_set, f)
    with open(processed_dir / "nli_val_combined.json", "w", encoding="utf-8") as f:
        json.dump(val_set, f)
    
    print(f"  ✅ Combined: {len(train_set)} train + {len(val_set)} val")
    print(f"  Saved to: nli_train_combined.json + nli_val_combined.json")


if __name__ == "__main__":
    print("=" * 60)
    print("  DATASET PREPROCESSING")
    print("=" * 60)
    
    process_fever()
    process_hover()
    process_vitaminc()
    create_combined_nli_dataset()
    
    print("\n" + "=" * 60)
    print("  ✅ All preprocessing complete!")
    print("  Next step: python scripts/train_lora.py")
    print("=" * 60)
