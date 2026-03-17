"""
Data Loader
============
Downloads and preprocesses FEVER, HoVer, and VitaminC datasets.

YOUR FRIEND CAN HELP HERE:
- Manually download large files if the script is slow
- Count labels in each dataset
- Check data quality
"""

import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from loguru import logger

# pandas imported lazily only when needed
# import pandas as pd

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def load_fever_dataset(
    split: str = "train",
    max_samples: Optional[int] = None
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load FEVER dataset using HuggingFace datasets library.
    
    The FEVER dataset has:
    - Claims: factual statements
    - Labels: SUPPORTS, REFUTES, NOT ENOUGH INFO
    - Evidence: Wikipedia sentence IDs that support the label
    
    Args:
        split: "train", "validation", or "test" (labelled_dev for FEVER)
        max_samples: Limit number of samples (for testing/development)
        
    Returns:
        Tuple of (claims_list, evidence_docs_list)
    """
    from datasets import load_dataset
    
    logger.info(f"Loading FEVER dataset (split={split})...")
    
    try:
        # Try loading from HuggingFace
        dataset = load_dataset("fever", "v1.0", split=split, trust_remote_code=True)
    except Exception as e:
        logger.warning(f"Could not load from HuggingFace: {e}")
        logger.info("Trying to load from local files...")
        return _load_fever_local(split, max_samples)
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    claims = []
    for item in dataset:
        claim_data = {
            "id": item.get("id", ""),
            "claim": item["claim"],
            "label": item.get("label", "NOT ENOUGH INFO"),
            "evidence": item.get("evidence", []),
        }
        # Map numeric labels to text
        label_map = {0: "SUPPORTS", 1: "REFUTES", 2: "NOT ENOUGH INFO"}
        if isinstance(claim_data["label"], int):
            claim_data["label"] = label_map.get(claim_data["label"], "NOT ENOUGH INFO")
        
        claims.append(claim_data)
    
    logger.info(f"Loaded {len(claims)} claims from FEVER {split}")
    
    # Print label distribution
    _print_label_stats(claims)
    
    return claims


def load_hover_dataset(
    max_samples: Optional[int] = None
) -> List[Dict]:
    """
    Load HoVer dataset (multi-hop fact verification).
    
    HoVer requires connecting 2+ Wikipedia articles to verify claims.
    This is the HARDER dataset.
    
    Args:
        max_samples: Limit number of samples
        
    Returns:
        List of claim dicts with multi-hop evidence
    """
    from datasets import load_dataset
    
    logger.info("Loading HoVer dataset...")
    
    try:
        dataset = load_dataset("hover", split="train", trust_remote_code=True)
    except Exception as e:
        logger.warning(f"Could not load HoVer: {e}. This dataset may need manual download.")
        return []
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    claims = []
    for item in dataset:
        claims.append({
            "id": item.get("uid", ""),
            "claim": item["claim"],
            "label": item.get("label", ""),
            "supporting_facts": item.get("supporting_facts", []),
            "num_hops": item.get("num_hops", 1),
        })
    
    logger.info(f"Loaded {len(claims)} claims from HoVer")
    return claims


def load_vitaminc_dataset(
    split: str = "train",
    max_samples: Optional[int] = None
) -> List[Dict]:
    """
    Load VitaminC dataset (contrastive fact verification).
    
    VitaminC has pairs of similar claims where one is true and one is false.
    Tests if the model can spot subtle differences.
    
    Args:
        split: "train", "validation", or "test"
        max_samples: Limit number of samples
        
    Returns:
        List of claim dicts with contrastive pairs
    """
    from datasets import load_dataset
    
    logger.info(f"Loading VitaminC dataset (split={split})...")
    
    try:
        dataset = load_dataset("tals/vitaminc", split=split, trust_remote_code=True)
    except Exception as e:
        logger.warning(f"Could not load VitaminC: {e}")
        return []
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    claims = []
    for item in dataset:
        claims.append({
            "claim": item["claim"],
            "evidence": item.get("evidence", ""),
            "label": item.get("label", ""),
        })
    
    logger.info(f"Loaded {len(claims)} claims from VitaminC {split}")
    return claims


def load_wikipedia_corpus(
    max_docs: Optional[int] = None,
    source: str = "fever"
) -> List[Dict]:
    """
    Load Wikipedia paragraphs as the evidence corpus.
    
    For the FEVER task, we use the FEVER-provided Wikipedia dump
    which has pre-processed Wikipedia pages split into sentences.
    
    Args:
        max_docs: Limit number of documents (start small!)
        source: "fever" for FEVER wiki dump, "sample" for demo
        
    Returns:
        List of dicts with 'id' and 'text' keys
    """
    if source == "sample":
        return _get_sample_corpus()
    
    # Try loading FEVER Wikipedia dump
    wiki_path = RAW_DATA_DIR / "wiki-pages"
    
    if not wiki_path.exists():
        logger.warning(
            f"Wikipedia corpus not found at {wiki_path}. "
            "Using sample corpus. To use real data:\n"
            "1. Download FEVER Wikipedia pages from https://fever.ai/resources.html\n"
            "2. Extract to data/raw/wiki-pages/\n"
            "YOUR FRIEND CAN DO THIS — it's just downloading and extracting files!"
        )
        return _get_sample_corpus()
    
    logger.info("Loading Wikipedia corpus from FEVER dump...")
    documents = []
    
    for jsonl_file in sorted(wiki_path.glob("*.jsonl")):
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                documents.append({
                    "id": doc.get("id", ""),
                    "text": doc.get("text", doc.get("lines", "")),
                })
                
                if max_docs and len(documents) >= max_docs:
                    logger.info(f"Loaded {len(documents)} documents (limited)")
                    return documents
    
    logger.info(f"Loaded {len(documents)} documents from Wikipedia")
    return documents


def save_processed_data(data: list, filename: str) -> Path:
    """Save processed data to disk."""
    save_path = PROCESSED_DATA_DIR / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    
    logger.info(f"Saved {len(data)} items to {save_path}")
    return save_path


def load_processed_data(filename: str) -> list:
    """Load processed data from disk."""
    load_path = PROCESSED_DATA_DIR / filename
    
    with open(load_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    logger.info(f"Loaded {len(data)} items from {load_path}")
    return data


# ========== Helper Functions ==========

def _print_label_stats(claims: List[Dict]):
    """Print label distribution statistics."""
    from collections import Counter
    labels = Counter(c.get("label", "unknown") for c in claims)
    total = sum(labels.values())
    
    logger.info("Label Distribution:")
    for label, count in labels.most_common():
        pct = (count / total) * 100
        logger.info(f"  {label}: {count} ({pct:.1f}%)")


def _load_fever_local(split: str, max_samples: Optional[int]) -> List[Dict]:
    """Load FEVER from local JSONL files (if HuggingFace download fails)."""
    file_map = {
        "train": "train.jsonl",
        "validation": "shared_task_dev.jsonl",
        "test": "shared_task_test.jsonl",
    }
    
    filepath = RAW_DATA_DIR / "fever" / file_map.get(split, "train.jsonl")
    
    if not filepath.exists():
        logger.error(f"FEVER file not found: {filepath}")
        logger.info(
            "Please download FEVER data from https://fever.ai/resources.html "
            "and place files in data/raw/fever/"
        )
        return []
    
    claims = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            claims.append({
                "id": item.get("id", ""),
                "claim": item["claim"],
                "label": item.get("label", "NOT ENOUGH INFO"),
                "evidence": item.get("evidence", []),
            })
            if max_samples and len(claims) >= max_samples:
                break
    
    return claims


def _get_sample_corpus() -> List[Dict]:
    """Small sample corpus for development/testing."""
    return [
        {"id": "wiki_eiffel", "text": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889."},
        {"id": "wiki_paris", "text": "Paris is the capital and most populous city of France, with an official estimated population of 2,102,650 residents."},
        {"id": "wiki_obama", "text": "Barack Hussein Obama II is an American politician who served as the 44th president of the United States from 2009 to 2017. Born in Honolulu, Hawaii, Obama is a graduate of Columbia University and Harvard Law School."},
        {"id": "wiki_einstein", "text": "Albert Einstein was a German-born theoretical physicist. He received the 1921 Nobel Prize in Physics for his discovery of the law of the photoelectric effect."},
        {"id": "wiki_relativity", "text": "The theory of relativity usually encompasses two interrelated physics theories by Albert Einstein: special relativity and general relativity, proposed and published in 1905 and 1915, respectively."},
        {"id": "wiki_titanic_film", "text": "Titanic is a 1997 American epic romance and disaster film directed, written, produced, and co-edited by James Cameron."},
        {"id": "wiki_avatar", "text": "Avatar is a 2009 American epic science fiction film directed, written, co-produced, and co-edited by James Cameron."},
        {"id": "wiki_moon", "text": "The Moon is Earth's only natural satellite. It is a rocky body with a surface covered in impact craters, not made of cheese."},
        {"id": "wiki_earth", "text": "Earth is the third planet from the Sun and the only astronomical object known to harbor life."},
        {"id": "wiki_python_lang", "text": "Python is a high-level, general-purpose programming language created by Guido van Rossum, first released in 1991."},
        {"id": "wiki_tesla", "text": "Tesla, Inc. is an American multinational automotive and clean energy company. Elon Musk became its CEO and largest shareholder."},
        {"id": "wiki_musk", "text": "Elon Reeve Musk is a businessman known for his key roles in SpaceX and Tesla, Inc. He is one of the wealthiest people in the world."},
        {"id": "wiki_london", "text": "London is the capital and largest city of England and the United Kingdom, with a population of around 8.8 million."},
        {"id": "wiki_newton", "text": "Sir Isaac Newton was an English polymath active as a mathematician, physicist, and astronomer. He formulated the laws of motion and universal gravitation."},
        {"id": "wiki_gravity", "text": "Gravity is a fundamental interaction which causes mutual attraction between all things that have mass. Newton's law of universal gravitation describes this force."},
    ]
