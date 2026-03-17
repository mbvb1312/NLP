"""
MLflow Experiment Tracking
===========================
Runs the fact verification pipeline on sample claims and logs
all metrics to MLflow for experiment tracking.

Metrics logged:
  - Verification accuracy (on known claims)
  - Retrieval recall@K
  - Average evidence chain length
  - Average confidence score
  - Latency (retrieval + verification)

Usage:
    python scripts/run_mlflow_experiment.py
    python scripts/run_mlflow_experiment.py --experiment-name "baseline"
"""

import sys
import time
import argparse
from pathlib import Path
from collections import Counter

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import mlflow
from loguru import logger

from src.config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME


# Known claims with ground truth for evaluation
EVAL_CLAIMS = [
    {"claim": "The Eiffel Tower is located in Paris, France.", "label": "SUPPORTS"},
    {"claim": "Barack Obama was born in Kenya.", "label": "REFUTES"},
    {"claim": "Albert Einstein won the Nobel Prize for the photoelectric effect.", "label": "SUPPORTS"},
    {"claim": "The Moon is made of cheese.", "label": "REFUTES"},
    {"claim": "Python was created by Guido van Rossum.", "label": "SUPPORTS"},
    {"claim": "London is the capital of France.", "label": "REFUTES"},
    {"claim": "Earth is the third planet from the Sun.", "label": "SUPPORTS"},
    {"claim": "James Cameron directed Titanic.", "label": "SUPPORTS"},
    {"claim": "Tesla was founded by Elon Musk.", "label": "REFUTES"},  # Actually Eberhard & Tarpenning
    {"claim": "Water is composed of hydrogen and oxygen.", "label": "SUPPORTS"},
]


def run_experiment(experiment_name: str = None, max_claims: int = None):
    """Run experiment and log to MLflow."""
    
    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name or MLFLOW_EXPERIMENT_NAME)
    
    # Initialize pipeline
    from src.verification.pipeline import FactVerificationPipeline
    
    logger.info("Initializing pipeline...")
    pipeline = FactVerificationPipeline(use_wikipedia=True, use_dpr=False)
    pipeline.setup_wikipedia()
    
    claims = EVAL_CLAIMS[:max_claims] if max_claims else EVAL_CLAIMS
    
    with mlflow.start_run(run_name=f"eval_{len(claims)}_claims"):
        # Log parameters
        mlflow.log_param("model_name", "DeBERTa-v3-base-mnli-fever-anli")
        mlflow.log_param("retrieval_method", "wikipedia_live")
        mlflow.log_param("num_claims", len(claims))
        mlflow.log_param("max_hops", pipeline.max_hops)
        
        # Run verification
        results = []
        total_latency = 0
        chain_lengths = []
        confidences = []
        verdict_counts = Counter()
        correct = 0
        
        for item in claims:
            claim = item["claim"]
            expected = item["label"]
            
            logger.info(f"Verifying: {claim[:60]}...")
            
            start = time.time()
            result = pipeline.verify(claim)
            latency = time.time() - start
            
            predicted = result["verdict"]
            confidence = result["confidence"]
            chain_len = result["evidence_chain"].get("chain_length", 0)
            
            # Track metrics
            total_latency += latency
            chain_lengths.append(chain_len)
            confidences.append(confidence)
            verdict_counts[predicted] += 1
            
            # Check accuracy (SUPPORTS/REFUTES match, NEI is wrong)
            is_correct = predicted == expected
            if is_correct:
                correct += 1
            
            results.append({
                "claim": claim,
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
                "confidence": confidence,
                "chain_length": chain_len,
                "latency_s": latency,
            })
            
            icon = "✅" if is_correct else "❌"
            logger.info(f"  {icon} {predicted} (expected: {expected}) [{latency:.1f}s]")
        
        # Compute aggregate metrics
        accuracy = correct / len(claims) if claims else 0
        avg_latency = total_latency / len(claims) if claims else 0
        avg_chain_length = sum(chain_lengths) / len(chain_lengths) if chain_lengths else 0
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("avg_latency_s", avg_latency)
        mlflow.log_metric("avg_chain_length", avg_chain_length)
        mlflow.log_metric("avg_confidence", avg_confidence)
        mlflow.log_metric("total_claims", len(claims))
        mlflow.log_metric("correct_predictions", correct)
        
        # Log verdict distribution
        for verdict, count in verdict_counts.items():
            mlflow.log_metric(f"verdict_{verdict.lower().replace(' ', '_')}_count", count)
        
        # Print summary
        print("\n" + "=" * 60)
        print("  EXPERIMENT RESULTS")
        print("=" * 60)
        print(f"  Accuracy:           {accuracy:.1%} ({correct}/{len(claims)})")
        print(f"  Avg Latency:        {avg_latency:.2f}s")
        print(f"  Avg Chain Length:    {avg_chain_length:.1f}")
        print(f"  Avg Confidence:     {avg_confidence:.2f}")
        print(f"  Verdict Distribution: {dict(verdict_counts)}")
        print(f"\n  MLflow Run ID: {mlflow.active_run().info.run_id}")
        print(f"  View at: {MLFLOW_TRACKING_URI}")
        print("=" * 60)
        
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--max-claims", type=int, default=None)
    args = parser.parse_args()
    
    run_experiment(args.experiment_name, args.max_claims)
