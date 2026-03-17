"""
FastAPI Fact Verification API
==============================
REST API that lets anyone verify claims by sending HTTP requests.

ENDPOINTS:
  POST /verify         → Verify a single claim
  POST /verify/batch   → Verify multiple claims at once
  GET  /health         → Check if API is running
  GET  /metrics        → Prometheus metrics

EXAMPLE USAGE:
  curl -X POST http://localhost:8000/verify \
    -H "Content-Type: application/json" \
    -d '{"claim": "The Eiffel Tower is in Paris"}'

RESPONSE:
  {
    "claim": "The Eiffel Tower is in Paris",
    "verdict": "SUPPORTS",
    "confidence": 0.95,
    "evidence_chain": [...],
    "explanation": "..."
  }
"""

import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from loguru import logger

from src.config import API_HOST, API_PORT, PROJECT_ROOT

# ========== Pydantic Models (Define API request/response shapes) ==========

class ClaimRequest(BaseModel):
    """What the user sends to verify a claim."""
    claim: str = Field(..., description="The factual claim to verify", min_length=5)
    top_k: Optional[int] = Field(10, description="Number of evidence documents to retrieve")
    max_hops: Optional[int] = Field(3, description="Maximum evidence chain hops")

class BatchClaimRequest(BaseModel):
    """Multiple claims at once."""
    claims: List[str] = Field(..., description="List of claims to verify")

class EvidenceNodeResponse(BaseModel):
    """A single evidence piece in the response."""
    hop: int
    doc_id: str
    text: str
    score: float
    query_used: str

class VerificationResponse(BaseModel):
    """What the API returns after verification."""
    claim: str
    verdict: str
    confidence: float
    probabilities: dict
    evidence_chain: dict
    explanation: str
    processing_time_ms: float

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    pipeline_ready: bool
    num_documents: int
    retriever_type: str


# ========== Create FastAPI App ==========

app = FastAPI(
    title="Fact Verification API",
    description="Multi-hop retrieval-augmented fact verification system",
    version="1.0.0",
    docs_url="/docs",      # Swagger UI at /docs
    redoc_url="/redoc",    # ReDoc at /redoc
)

# Allow cross-origin requests (so frontend can call this API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # In production, restrict this!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for the web frontend
STATIC_DIR = PROJECT_ROOT / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Global pipeline variable (loaded on startup)
pipeline = None


@app.on_event("startup")
async def startup_event():
    """
    Runs when the API starts up.
    Loads the pipeline with a small demo corpus if no index exists.
    """
    global pipeline
    from src.verification.pipeline import FactVerificationPipeline
    from src.config import INDEX_DIR
    
    logger.info("Starting Fact Verification API...")
    
    # Initialize pipeline with Wikipedia (works for ANY claim, no data needed)
    pipeline = FactVerificationPipeline(use_wikipedia=True, use_dpr=False)
    
    # Wikipedia mode — ready immediately, no local data required
    pipeline.setup_wikipedia()
    logger.info("Pipeline ready with Wikipedia retrieval!")
    
    # Also load local TF-IDF index if available (supplements Wikipedia)
    tfidf_index_path = INDEX_DIR / "tfidf_index.pkl"
    if tfidf_index_path.exists():
        try:
            pipeline.load_indices(tfidf_path=tfidf_index_path)
            logger.info("Also loaded local TF-IDF index as supplement!")
        except Exception as e:
            logger.warning(f"Could not load local index: {e} (Wikipedia still works)")
    else:
        logger.info("No local index found. Using Wikipedia only.")


@app.get("/", include_in_schema=False)
async def root():
    """Serve the web frontend."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Fact Verification API. Visit /docs for Swagger UI."}


@app.get("/metrics")
async def prometheus_metrics():
    """Expose Prometheus metrics."""
    from src.monitoring.metrics import get_metrics, CONTENT_TYPE_LATEST
    return Response(
        content=get_metrics(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check if the API and pipeline are healthy."""
    return HealthResponse(
        status="healthy" if pipeline and pipeline.is_ready else "not ready",
        pipeline_ready=pipeline.is_ready if pipeline else False,
        num_documents=len(pipeline.tfidf.documents) if pipeline else 0,
        retriever_type="tfidf"
    )


@app.post("/verify", response_model=VerificationResponse)
async def verify_claim(request: ClaimRequest):
    """
    Verify a single factual claim.
    
    Returns verdict (SUPPORTS/REFUTES/NOT ENOUGH INFO),
    confidence score, evidence chain, and explanation.
    """
    if not pipeline or not pipeline.is_ready:
        raise HTTPException(status_code=503, detail="Pipeline not ready")
    
    start_time = time.time()
    
    try:
        result = pipeline.verify(request.claim)
    except Exception as e:
        logger.error(f"Verification error: {e}")
        raise HTTPException(status_code=500, detail=f"Verification failed: {str(e)}")
    
    processing_time = (time.time() - start_time) * 1000  # Convert to ms
    
    return VerificationResponse(
        claim=request.claim,
        verdict=result["verdict"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        evidence_chain=result["evidence_chain"],
        explanation=result["explanation"],
        processing_time_ms=round(processing_time, 2),
    )


@app.post("/verify/batch")
async def verify_batch(request: BatchClaimRequest):
    """Verify multiple claims at once."""
    if not pipeline or not pipeline.is_ready:
        raise HTTPException(status_code=503, detail="Pipeline not ready")
    
    results = []
    for claim in request.claims:
        start = time.time()
        result = pipeline.verify(claim)
        elapsed = (time.time() - start) * 1000
        
        results.append({
            "claim": claim,
            "verdict": result["verdict"],
            "confidence": result["confidence"],
            "evidence_chain": result["evidence_chain"],
            "processing_time_ms": round(elapsed, 2),
        })
    
    return {"results": results, "total_claims": len(request.claims)}


def _get_demo_documents():
    """
    Small demo corpus for testing when no real data is loaded.
    In production, this is replaced by FEVER Wikipedia corpus.
    """
    return [
        {"id": "wiki_eiffel", "text": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889."},
        {"id": "wiki_paris", "text": "Paris is the capital and most populous city of France, with an official estimated population of 2,102,650 residents. It has been one of Europe's major centres of finance, diplomacy, commerce, culture, and fashion."},
        {"id": "wiki_obama", "text": "Barack Hussein Obama II is an American politician who served as the 44th president of the United States from 2009 to 2017. Born in Honolulu, Hawaii, Obama is a graduate of Columbia University and Harvard Law School."},
        {"id": "wiki_einstein", "text": "Albert Einstein was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time. He received the 1921 Nobel Prize in Physics for his discovery of the law of the photoelectric effect."},
        {"id": "wiki_relativity", "text": "The theory of relativity usually encompasses two interrelated physics theories by Albert Einstein: special relativity and general relativity, proposed and published in 1905 and 1915, respectively."},
        {"id": "wiki_titanic_film", "text": "Titanic is a 1997 American epic romance and disaster film directed, written, produced, and co-edited by James Cameron. It stars Leonardo DiCaprio and Kate Winslet."},
        {"id": "wiki_avatar", "text": "Avatar is a 2009 American epic science fiction film directed, written, co-produced, and co-edited by James Cameron. The film stars Sam Worthington, Zoe Saldaña, and Sigourney Weaver."},
        {"id": "wiki_cameron", "text": "James Francis Cameron is a Canadian filmmaker. He is a major figure in the post-New Hollywood era. He first gained recognition for directing The Terminator and went on to direct Aliens, Titanic, and Avatar."},
        {"id": "wiki_moon", "text": "The Moon is Earth's only natural satellite. It is the fifth largest satellite in the Solar System and the largest and most massive relative to its parent planet. The Moon is a rocky body with a surface covered in impact craters."},
        {"id": "wiki_earth", "text": "Earth is the third planet from the Sun and the only astronomical object known to harbor life. About 71% of Earth's surface is made up of water, mostly by oceans. Earth's atmosphere consists primarily of nitrogen and oxygen."},
        {"id": "wiki_water", "text": "Water is an inorganic compound with the chemical formula H2O. It is a transparent, tasteless, odorless, and nearly colorless chemical substance. It is the main constituent of Earth's hydrosphere and the fluids of all known living organisms."},
        {"id": "wiki_sun", "text": "The Sun is the star at the center of the Solar System. It is a nearly perfect ball of hot plasma heated to incandescence by nuclear fusion reactions in its core, radiating the energy mainly as visible light, ultraviolet, and infrared radiation."},
        {"id": "wiki_python", "text": "Python is a high-level, general-purpose programming language created by Guido van Rossum. First released in 1991, Python's design philosophy emphasizes code readability with the use of significant indentation."},
        {"id": "wiki_tesla", "text": "Tesla, Inc. is an American multinational automotive and clean energy company headquartered in Austin, Texas. The company was founded in 2003 by Martin Eberhard and Marc Tarpenning, and Elon Musk became its largest shareholder and CEO."},
        {"id": "wiki_musk", "text": "Elon Reeve Musk is a businessman and investor known for his key roles in the space company SpaceX and the electric vehicle maker Tesla, Inc. He is the wealthiest person in the world."},
    ]


# Run with: uvicorn src.api.main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
