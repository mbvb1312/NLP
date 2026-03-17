"""Quick fix: Save the real HoVer data that was downloaded but failed to save."""
import sys, json, urllib.request
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

raw_dir = project_root / "data" / "raw" / "hover"
raw_dir.mkdir(parents=True, exist_ok=True)

url = "https://raw.githubusercontent.com/hover-nlp/hover/main/data/hover/hover_train_release_v1.1.json"
save_path = raw_dir / "hover_train.json"

print("Downloading real HoVer data...")
urllib.request.urlretrieve(url, str(save_path))

with open(save_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"✅ Downloaded {len(data)} real multi-hop samples")
print(f"Sample: {json.dumps(data[0], indent=2)[:300]}")

# Fix: convert all values to strings/lists that datasets can handle
clean_data = []
for item in data:
    clean_data.append({
        "uid": str(item.get("uid", "")),
        "claim": str(item.get("claim", "")),
        "label": str(item.get("label", "")),
        "num_hops": int(item.get("num_hops", 1)),
        "supporting_facts": json.dumps(item.get("supporting_facts", [])),  # serialize as string
    })

from datasets import Dataset
ds = Dataset.from_list(clean_data)
ds.save_to_disk(str(raw_dir / "train"))
print(f"✅ Saved {len(ds)} samples to {raw_dir / 'train'}")

from collections import Counter
print(f"Labels: {dict(Counter(ds['label']))}")
print(f"Hops: {dict(Counter(ds['num_hops']))}")
