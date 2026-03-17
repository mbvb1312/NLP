"""Quick verification that the new DeBERTa model works correctly."""
import sys, torch
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

print("=" * 60)
print("  DOWNLOADING + VERIFYING DeBERTa-v3-base-mnli-fever-anli")
print("=" * 60)

print(f"\nPyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import get_peft_model, LoraConfig, TaskType

model_name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
print(f"\nDownloading: {model_name}...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

# Check label mapping
print(f"\nModel label mapping:")
for idx, label in model.config.id2label.items():
    print(f"  {idx}: {label}")

# Check model size
total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal parameters: {total_params:,}")
print(f"Model size (FP32): {total_params * 4 / 1024**3:.2f} GB")
print(f"Model size (FP16): {total_params * 2 / 1024**3:.2f} GB")

# Test LoRA
print("\nApplying LoRA (all-linear)...")
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
    lora_dropout=0.1, target_modules="all-linear", bias="none",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Test gradient checkpointing
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
print("Gradient checkpointing: OK")

# Test inference
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

inputs = tokenizer(
    "Paris is the capital city of France.",
    "The Eiffel Tower is located in Paris.",
    return_tensors="pt", max_length=256, truncation=True, padding="max_length"
).to(device)

with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
    pred_id = outputs.logits.argmax(dim=-1).item()
    pred_label = model.config.id2label[pred_id]

print(f"\nTest inference:")
print(f"  Evidence: Paris is the capital city of France.")
print(f"  Claim:    The Eiffel Tower is located in Paris.")
print(f"  Prediction: {pred_label} (id={pred_id})")
print(f"  Probs: entailment={probs[0]:.3f}, neutral={probs[1]:.3f}, contradiction={probs[2]:.3f}")

if device == "cuda":
    vram = torch.cuda.memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"\n  VRAM used: {vram:.2f} GB (out of {total:.1f} GB)")
    print(f"  VRAM headroom: {total - vram:.2f} GB")

print("\n" + "=" * 60)
print("  ALL CHECKS PASSED! Ready to train.")
print("=" * 60)
