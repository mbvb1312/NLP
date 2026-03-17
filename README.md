# NLP34 — Retrieval-Augmented Fact Verification with Evidence Chains

[![CI — Fact Verification](https://github.com/mbvb1312/NLP/actions/workflows/ci.yml/badge.svg)](https://github.com/mbvb1312/NLP/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-grade **multi-hop fact verification system** that retrieves evidence from Wikipedia in real-time, constructs multi-hop evidence chains, synthesizes cross-referenced evidence, and verifies claims using NLI (Natural Language Inference) with explainable reasoning.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A["📝 User Claim"] --> B["🔄 Claim Normalizer<br/>(Typo Correction)"]
    B --> C["🔍 Multi-Angle Query<br/>Decomposition"]
    C --> D["🌐 Wikipedia Live<br/>Retriever"]
    C --> E["📊 TF-IDF<br/>Retriever"]
    C --> F["🧠 DPR Dense<br/>Retriever"]
    D --> G["🔗 Multi-Hop<br/>Evidence Chain Builder"]
    E --> G
    F --> G
    G --> H["🧬 Evidence Synthesizer<br/>(Cross-Reference + Sub-Claims)"]
    H --> I["⚖️ NLI Verifier<br/>(DeBERTa-v3 MNLI)"]
    I --> J["✅ SUPPORTS<br/>❌ REFUTES<br/>❓ NOT ENOUGH INFO"]

    style A fill:#3b82f6,color:#fff
    style G fill:#8b5cf6,color:#fff
    style H fill:#ec4899,color:#fff
    style I fill:#10b981,color:#fff
    style J fill:#f59e0b,color:#000
```

---

## 🔗 How Multi-Hop Reasoning Works

The system doesn't just do a single search — it performs **iterative, multi-hop evidence retrieval**:

### Hop Selection Strategy

1. **Hop 1 — Direct Search**: The original claim is used as a query. Wikipedia returns the most directly relevant articles.
2. **Hop 2 — Entity Bridging**: Entities discovered in Hop 1 results (that weren't in the original claim) become **bridge entities**. These are used to form new queries that find *connecting* evidence.
3. **Hop 3 — Verification Angles**: The system decomposes the claim into subject/predicate/object and constructs alternative queries that test the claim from different angles.

### How Hops Are Interconnected

```
Claim: "CSK ex captain is Dhoni"
  │
  ├─ Hop 1: Query "CSK captain" → Wikipedia: "Chennai Super Kings" article
  │    └─ Discovers entities: {Chennai Super Kings, IPL, cricket, captain}
  │
  ├─ Hop 2: Query "Dhoni CSK captain" → Wikipedia: "MS Dhoni" article  
  │    └─ Bridge entity "MS Dhoni" connects CSK ↔ Dhoni
  │
  └─ Hop 3: Query "Chennai Super Kings captain history" → Additional evidence
       └─ Confirms captaincy timeline
```

### How Inference Flows Between Components

```
Raw Claim → [Normalizer] → Fixed Claim
  → [Multi-Angle Decomposition] → 3-5 search queries
    → [Wikipedia Retriever] → Raw paragraphs per query
      → [Evidence Chain Builder] → Ordered chain of evidence nodes
        → [Evidence Synthesizer]
          ├─ Extract relevant sentences (not full paragraphs)
          ├─ Cross-reference entities across documents  
          ├─ Decompose claim into sub-claims
          └─ Map evidence to each sub-claim
            → [NLI Verifier]
              ├─ Verify synthesized evidence (weight: 0.5)
              ├─ Verify each sub-claim (weight: 0.3)
              ├─ Verify individual evidence pieces (weight: 0.2)
              └─ Intelligent weighted voting → Final Verdict
```

---

## 📁 Project Structure

```
NLP34-FactVerification/
├── src/
│   ├── config.py                          # All configuration constants
│   ├── api/
│   │   └── main.py                        # FastAPI REST API (serves web UI)
│   ├── retrieval/
│   │   ├── tfidf_retriever.py             # TF-IDF keyword-based retrieval
│   │   ├── dpr_retriever.py               # Dense Passage Retrieval + FAISS
│   │   ├── hybrid_retriever.py            # RRF fusion of TF-IDF + DPR
│   │   └── wikipedia_retriever.py         # Live Wikipedia API retriever
│   ├── evidence/
│   │   ├── chain_builder.py               # Multi-hop evidence chain construction
│   │   └── synthesizer.py                 # Evidence synthesis + cross-referencing
│   ├── verification/
│   │   ├── pipeline.py                    # End-to-end verification pipeline
│   │   └── nli_verifier.py                # NLI model with intelligent voting
│   ├── data/
│   │   └── data_loader.py                 # FEVER/HoVer/VitaminC data loading
│   └── monitoring/
│       └── metrics.py                     # Prometheus metrics collection
├── static/
│   └── index.html                         # Premium web frontend (1400+ lines)
├── scripts/
│   ├── train_lora.py                      # LoRA fine-tuning script
│   ├── evaluate.py                        # Benchmark evaluation
│   ├── run_mlflow_experiment.py           # MLflow experiment tracking
│   ├── visualize_chain.py                 # Interactive chain visualization
│   ├── download_all.py                    # Dataset downloader
│   ├── preprocess_data.py                 # Data preprocessing
│   └── demo.py                            # Quick demo script
├── tests/
│   ├── test_retrieval.py                  # TF-IDF retriever tests
│   ├── test_evidence.py                   # Evidence chain builder tests
│   └── test_verification.py               # NLI verifier + pipeline tests
├── models/
│   ├── cross-encoder/                     # Cross-encoder for re-ranking
│   ├── dpr-replacement/                   # Sentence-BERT DPR alternative
│   └── sentence-bert/                     # Sentence embeddings model
├── monitoring/
│   ├── prometheus.yml                     # Prometheus scrape config
│   └── grafana/                           # Grafana dashboards + provisioning
├── data/
│   ├── raw/                               # Original datasets (DVC-managed)
│   └── processed/                         # Preprocessed JSON files
├── .github/workflows/
│   ├── ci.yml                             # CI: lint → test → Docker build
│   └── deploy-pages.yml                   # CD: GitHub Pages deployment
├── Dockerfile                             # Production Docker image
├── docker-compose.yml                     # Full stack (API + Prometheus + Grafana)
├── dvc.yaml                               # DVC pipeline (download → preprocess → evaluate)
├── Makefile                               # Unified build commands
├── pyproject.toml                         # Python project configuration
├── requirements.txt                       # Python dependencies
└── README.md                              # This file
```

---

## 🚀 Quick Start

### Option 1: Local Setup

```bash
# Clone the repository
git clone https://github.com/mbvb1312/NLP.git
cd NLP/NLP34-FactVerification

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Start the API (with web UI)
uvicorn src.api.main:app --reload
# Open http://localhost:8000 in your browser
```

### Option 2: Docker

```bash
# Start everything (API + Prometheus + Grafana)
docker-compose up -d

# Access:
#   Web UI:     http://localhost:8000
#   API Docs:   http://localhost:8000/docs
#   Prometheus: http://localhost:9090
#   Grafana:    http://localhost:3000 (admin/factcheck123)
```

### Option 3: Makefile

```bash
make install     # Install dependencies
make serve       # Start the API
make test        # Run tests
make lint        # Run linter
make docker-up   # Start Docker stack
make evaluate    # Run evaluation
```

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI (FactChain frontend) |
| `/verify` | POST | Verify a single claim |
| `/verify/batch` | POST | Verify multiple claims |
| `/health` | GET | Health check + pipeline status |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | Swagger API documentation |

### Example: Verify a Claim

```bash
curl -X POST http://localhost:8000/verify \
  -H "Content-Type: application/json" \
  -d '{"claim": "The Eiffel Tower is in Berlin"}'
```

**Response:**
```json
{
  "claim": "The Eiffel Tower is in Berlin",
  "verdict": "REFUTES",
  "confidence": 0.94,
  "probabilities": {
    "SUPPORTS": 0.03,
    "REFUTES": 0.94,
    "NOT ENOUGH INFO": 0.03
  },
  "evidence_chain": {
    "claim": "The Eiffel Tower is in Berlin",
    "chain_length": 3,
    "evidence_chain": [
      {"hop": 1, "doc_id": "Eiffel Tower", "text": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris...", "score": 0.95}
    ]
  },
  "explanation": "The claim is REFUTED. Evidence shows the Eiffel Tower is in Paris, France, not Berlin."
}
```

---

## 🔬 MLOps & Monitoring

### MLflow Experiment Tracking

```bash
python scripts/run_mlflow_experiment.py
# Logs: accuracy, latency, chain length, confidence, verdict distribution
```

### DVC Data Pipeline

```bash
dvc repro         # Run full pipeline (download → preprocess → evaluate)
dvc dag           # Visualize pipeline DAG
dvc metrics show  # Show latest metrics
```

### Monitoring Stack

- **Prometheus** scrapes `/metrics` every 15s
- **Grafana** dashboard shows: request rate, latency, verdict distribution, confidence, chain length, error rate

---

## 🧪 Datasets

| Dataset | Size | Task | Multi-Hop |
|---------|------|------|-----------|
| **FEVER** | 185K+ claims | Wikipedia fact verification | No |
| **HoVer** | 26K claims | Multi-hop verification | Yes (2-4 hops) |
| **VitaminC** | 460K+ claims | Contrastive verification | No |

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **NLI Model** | DeBERTa-v3-base (fine-tuned on MNLI+FEVER+ANLI) |
| **Retrieval** | TF-IDF, DPR+FAISS, Wikipedia API, Hybrid RRF |
| **Evidence** | Multi-hop chain builder, cross-reference synthesizer |
| **API** | FastAPI + Uvicorn |
| **Frontend** | Vanilla HTML/CSS/JS (glassmorphism dark UI) |
| **MLOps** | MLflow, DVC, LoRA fine-tuning |
| **Monitoring** | Prometheus + Grafana |
| **CI/CD** | GitHub Actions (lint → test → Docker → deploy) |
| **Containerization** | Docker + Docker Compose |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
