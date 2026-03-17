"""
EVALUATION SCRIPT
==================
Tests the model on real benchmarks and gives you actual accuracy numbers.
Run this AFTER fine-tuning to see how much the model improved.

Automatically detects:
  - Base model: uses roberta-large-mnli (pre-trained, no fine-tuning)
  - LoRA model: reads adapter_config.json to find the base model + label mapping

Usage:
    python scripts/evaluate.py                    # Evaluate base model
    python scripts/evaluate.py --use_lora         # Evaluate fine-tuned model
"""

import sys
import json
import argparse
import time
from pathlib import Path
from collections import Counter

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel


def get_label_maps(model):
    """
    Get label maps dynamically from the model config.
    This works with ANY NLI model (RoBERTa, DeBERTa, etc.)
    """
    id2label = model.config.id2label if hasattr(model.config, "id2label") else {}

    # Map NLI labels to our fact-checking labels
    nli_to_verdict = {
        "entailment": "SUPPORTS", "ENTAILMENT": "SUPPORTS",
        "contradiction": "REFUTES", "CONTRADICTION": "REFUTES",
        "neutral": "NOT ENOUGH INFO", "NEUTRAL": "NOT ENOUGH INFO",
    }

    # Build label_map_reverse: model_id -> verdict
    label_map_reverse = {}
    for idx, nli_label in id2label.items():
        idx = int(idx)
        verdict = nli_to_verdict.get(nli_label, nli_label)
        label_map_reverse[idx] = verdict

    # Build label_map: verdict -> model_id
    label_map = {v: k for k, v in label_map_reverse.items()}

    return label_map, label_map_reverse


def load_model(use_lora: bool, device: str):
    """Load base or LoRA model. Auto-detects base model from adapter config."""

    if use_lora:
        lora_path = project_root / "models" / "lora-fact-verifier"

        # Try 'best' first, then root
        if (lora_path / "best" / "adapter_config.json").exists():
            lora_path = lora_path / "best"
        elif not (lora_path / "adapter_config.json").exists():
            print(f"  ERROR: LoRA model not found at {lora_path}")
            print("  Run train_lora.py first!")
            return None, None, {}, {}

        # Read base model name from adapter config
        adapter_config = json.loads((lora_path / "adapter_config.json").read_text())
        base_model_name = adapter_config.get(
            "base_model_name_or_path",
            "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        )

        print(f"  Base model (from adapter config): {base_model_name}")
        print(f"  Loading LoRA adapter from {lora_path}...")

        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name, num_labels=3
        )
        model = PeftModel.from_pretrained(model, str(lora_path))
    else:
        # Base model — use DeBERTa-v3-base (already trained on FEVER+ANLI)
        base_model_name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        print(f"  Loading base model: {base_model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name, num_labels=3
        )

    model.to(device)
    model.eval()

    # Get label maps dynamically from the model
    label_map, label_map_reverse = get_label_maps(model)
    print(f"  Label mapping: {label_map_reverse}")

    return model, tokenizer, label_map, label_map_reverse


def evaluate_vitaminc(model, tokenizer, device, label_map, label_map_reverse, max_samples=2000):
    """Evaluate on VitaminC — has evidence text, perfect for NLI eval."""
    
    print("\n" + "=" * 60)
    print("  Evaluating on VitaminC")
    print("=" * 60)
    
    data_path = project_root / "data" / "processed" / "vitaminc_train.json"
    if not data_path.exists():
        print("  ERROR: VitaminC data not found. Run preprocess_data.py first.")
        return
    
    with open(data_path, "r") as f:
        data = json.load(f)
    
    # Filter to samples with evidence, take random subset
    samples = [d for d in data if d.get("evidence") and d["label"] in label_map]
    if len(samples) > max_samples:
        import random
        random.seed(42)
        samples = random.sample(samples, max_samples)
    
    print(f"  Evaluating on {len(samples)} samples...")
    
    correct = 0
    total = 0
    per_class = {name: {"correct": 0, "total": 0} for name in label_map}
    
    start = time.time()
    
    with torch.no_grad():
        for i, item in enumerate(samples):
            inputs = tokenizer(
                item["evidence"],
                item["claim"],
                max_length=256,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            
            outputs = model(**inputs)
            pred_id = outputs.logits.argmax(dim=-1).item()
            pred_label = label_map_reverse.get(pred_id, "NOT ENOUGH INFO")
            true_label = item["label"]
            
            if pred_label == true_label:
                correct += 1
                per_class[true_label]["correct"] += 1
            per_class[true_label]["total"] += 1
            total += 1
            
            if (i + 1) % 500 == 0:
                print(f"    Progress: {i+1}/{len(samples)} — Acc so far: {correct/total:.3f}")
    
    elapsed = time.time() - start
    
    print(f"\n  📊 VitaminC Results:")
    print(f"  Overall Accuracy: {correct/total:.3f} ({correct}/{total})")
    print(f"  Speed: {total/elapsed:.0f} samples/sec")
    
    for name, stats in per_class.items():
        if stats["total"] > 0:
            acc = stats["correct"] / stats["total"]
            print(f"    {name}: {acc:.3f} ({stats['correct']}/{stats['total']})")


def evaluate_fever(model, tokenizer, device, label_map, label_map_reverse, max_samples=1000):
    """
    Evaluate on FEVER dev set.
    NOTE: FEVER claims don't come with evidence text by default,
    so we test the model's ability to classify when given the claim alone.
    This measures the model's "world knowledge" bias.
    """
    
    print("\n" + "=" * 60)
    print("  Evaluating on FEVER dev set (claim-only, no evidence)")
    print("=" * 60)
    
    data_path = project_root / "data" / "processed" / "fever_dev.json"
    if not data_path.exists():
        data_path = project_root / "data" / "processed" / "fever_train.json"
    if not data_path.exists():
        print("  ❌ FEVER data not found.")
        return
    
    with open(data_path, "r") as f:
        data = json.load(f)
    
    samples = [d for d in data if d["label"] in label_map]
    if len(samples) > max_samples:
        import random
        random.seed(42)
        samples = random.sample(samples, max_samples)
    
    print(f"  Evaluating on {len(samples)} samples (claim-only)...")
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for item in samples:
            # Without evidence — just the claim
            inputs = tokenizer(
                "No specific evidence available.",
                item["claim"],
                max_length=256,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            
            outputs = model(**inputs)
            pred_id = outputs.logits.argmax(dim=-1).item()
            pred_label = label_map_reverse.get(pred_id, "NOT ENOUGH INFO")
            
            if pred_label == item["label"]:
                correct += 1
            total += 1
    
    print(f"  Claim-only Accuracy: {correct/total:.3f} ({correct}/{total})")
    print(f"  (This measures bias — a good model should score ~33% here)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_lora", action="store_true", help="Evaluate LoRA model")
    parser.add_argument("--max_samples", type=int, default=2000, help="Max eval samples")
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    model_type = "LoRA fine-tuned" if args.use_lora else "Base (pre-trained)"
    print(f"Model: {model_type}")
    
    model, tokenizer, label_map, label_map_reverse = load_model(args.use_lora, device)
    if model is None:
        sys.exit(1)
    
    evaluate_vitaminc(model, tokenizer, device, label_map, label_map_reverse, args.max_samples)
    evaluate_fever(model, tokenizer, device, label_map, label_map_reverse, min(args.max_samples, 1000))
    
    print("\n" + "=" * 60)
    print("  Evaluation complete!")
    if not args.use_lora:
        print("  Run again with --use_lora after training to compare!")
    print("=" * 60)
