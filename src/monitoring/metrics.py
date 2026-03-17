"""
Prometheus Metrics for Monitoring
==================================
Tracks performance metrics that Grafana can display.

WHAT WE TRACK:
1. Retrieval latency (how fast is search?)
2. Verification latency (how fast is NLI?)
3. Verdict distribution (how many SUPPORTS vs REFUTES vs NEI?)
4. Confidence distribution (how sure is the model?)
5. Evidence chain length (how many hops on average?)
6. Total requests processed
"""

from prometheus_client import (
    Counter, Histogram, Gauge, Summary,
    generate_latest, CONTENT_TYPE_LATEST
)


# ========== Counters (things that only go up) ==========

TOTAL_REQUESTS = Counter(
    "fact_verification_requests_total",
    "Total number of verification requests",
    ["endpoint"]  # Can filter by endpoint
)

VERDICT_COUNTER = Counter(
    "fact_verification_verdicts_total",
    "Total verdicts by type",
    ["verdict"]  # SUPPORTS, REFUTES, NOT ENOUGH INFO
)

ERROR_COUNTER = Counter(
    "fact_verification_errors_total",
    "Total errors during verification",
    ["error_type"]
)


# ========== Histograms (distribution of values) ==========

RETRIEVAL_LATENCY = Histogram(
    "fact_verification_retrieval_latency_seconds",
    "Time spent on document retrieval",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

VERIFICATION_LATENCY = Histogram(
    "fact_verification_nli_latency_seconds",
    "Time spent on NLI verification",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)

TOTAL_LATENCY = Histogram(
    "fact_verification_total_latency_seconds",
    "Total end-to-end latency",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0]
)

CONFIDENCE_HISTOGRAM = Histogram(
    "fact_verification_confidence",
    "Distribution of confidence scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
)

CHAIN_LENGTH_HISTOGRAM = Histogram(
    "fact_verification_chain_length",
    "Distribution of evidence chain lengths",
    buckets=[0, 1, 2, 3, 4, 5]
)


# ========== Gauges (values that can go up or down) ==========

DOCUMENTS_INDEXED = Gauge(
    "fact_verification_documents_indexed",
    "Number of documents in the index"
)

MODEL_LOADED = Gauge(
    "fact_verification_model_loaded",
    "Whether the NLI model is loaded (1=yes, 0=no)"
)


# ========== Helper Functions ==========

def record_verification(verdict: str, confidence: float, chain_length: int, latency: float):
    """Record metrics for a single verification."""
    TOTAL_REQUESTS.labels(endpoint="/verify").inc()
    VERDICT_COUNTER.labels(verdict=verdict).inc()
    CONFIDENCE_HISTOGRAM.observe(confidence)
    CHAIN_LENGTH_HISTOGRAM.observe(chain_length)
    TOTAL_LATENCY.observe(latency)


def get_metrics():
    """Get all metrics in Prometheus format."""
    return generate_latest()
