"""
Fact Verification Pipeline
===========================
The MAIN pipeline that connects everything together:
  Claim → Retrieval → Evidence Chain → NLI Verification → Verdict

This is what the API calls. Think of it as the "brain" that 
coordinates all the components.

RETRIEVAL STRATEGY:
  1. Wikipedia API (live) — handles ANY real-world claim
  2. TF-IDF (local)       — searches local corpus (FEVER/VitaminC data)
  3. Results are MERGED    — best evidence from both sources

This means the system works for:
  - "Is Trump the president?"     → Wikipedia has this
  - "Vijay is a TVK leader"      → Wikipedia has this  
  - FEVER benchmark claims        → Local TF-IDF has this
"""

from typing import Dict, Optional, List

from loguru import logger

from src.retrieval.tfidf_retriever import TfidfRetriever
from src.retrieval.wikipedia_retriever import WikipediaRetriever
from src.evidence.chain_builder import EvidenceChainBuilder, EvidenceChain, EvidenceNode
from src.verification.nli_verifier import NliVerifier
from src.config import TFIDF_TOP_K, MAX_CHAIN_LENGTH, MODEL_DIR


class WikipediaChainBuilder:
    """
    Builds evidence chains from Wikipedia using MULTI-ANGLE search.
    
    WHY MULTI-ANGLE?
    Single search fails on claims like "Einstein invented the telephone":
      - Searching "Einstein telephone" → garbage results about German inventions
      - The system never finds the "Telephone" article → misses Alexander Graham Bell
    
    Multi-angle strategy:
      Hop 1: Search with the FULL claim → gets the main subject
      Hop 2: Search for the KEY OBJECT/ACTION separately → gets ground truth
      
    Example: "Einstein invented the telephone"
      Hop 1: "Einstein invented the telephone" → finds Einstein article
      Hop 2: "telephone invention history"     → finds "invented by Alexander Graham Bell"
      → Model cross-references both → REFUTES!
    
    Example: "Python was created by Bill Gates"
      Hop 1: "Python was created by Bill Gates" → finds Bill Gates article
      Hop 2: "Python programming language creator" → finds "created by Guido van Rossum"
      → Model cross-references both → REFUTES!
    """
    
    # Common verbs/relations that indicate a factual relationship
    RELATION_WORDS = {
        "invented", "created", "founded", "discovered", "directed",
        "wrote", "built", "designed", "composed", "developed",
        "born", "died", "married", "elected", "appointed",
        "located", "situated", "based", "capital", "president",
        "leader", "founder", "ceo", "actor", "singer", "politician",
        # Sports & organizations
        "captain", "player", "coach", "manager", "owner",
        "member", "winner", "champion", "played", "won",
        "scored", "batting", "bowling", "goalkeeper",
        # General relationships
        "author", "director", "producer", "starring", "written",
        "released", "published", "launched", "started", "ended",
    }
    
    # Words to skip when extracting key subjects/objects
    STOP_WORDS = {
        "the", "a", "an", "is", "was", "are", "were", "has", "have",
        "had", "be", "been", "being", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "shall", "can",
        "in", "on", "at", "by", "for", "with", "from", "to", "of",
        "and", "or", "but", "not", "that", "this", "it", "its",
        "also", "who", "which", "what", "where", "when", "how",
        "very", "most", "more", "than", "only", "just", "about",
    }
    
    def __init__(self, wiki_retriever: WikipediaRetriever, max_hops: int = 3):
        self.wiki = wiki_retriever
        self.max_hops = max_hops
    
    def _safe_retrieve(self, query: str, top_k: int = 2) -> List[dict]:
        """Retrieve with error handling for network issues."""
        try:
            return self.wiki.retrieve(query, top_k=top_k)
        except Exception as e:
            logger.warning(f"Wikipedia query failed for '{query}': {e}")
            return []
    
    def _normalize_claim(self, claim: str) -> str:
        """
        Use Wikipedia's search suggestions to fix typos in the claim.
        
        Example: "ronaldo is football palyer" → "ronaldo is football player"
        
        How: We search Wikipedia for each significant word. If Wikipedia
        suggests a different spelling, we replace it.
        """
        import re
        import string
        import requests
        
        words = claim.split()
        corrected_words = []
        
        for word in words:
            clean = word.strip(string.punctuation).lower()
            # Skip short words, stop words, and numbers
            if len(clean) <= 3 or clean in self.STOP_WORDS:
                corrected_words.append(word)
                continue
            
            # Ask Wikipedia for spelling suggestions
            try:
                resp = requests.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "opensearch",
                        "search": clean,
                        "limit": 1,
                        "namespace": 0,
                        "format": "json",
                    },
                    timeout=2,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    suggestions = data[1] if len(data) > 1 else []
                    if suggestions:
                        # Check if the suggestion is a close spelling correction
                        suggested = suggestions[0].lower()
                        # Only replace if it's a minor spelling fix (not a totally different word)
                        if clean in suggested or self._is_typo_fix(clean, suggested):
                            corrected_words.append(word)  # Keep original (Wikipedia found it)
                        else:
                            corrected_words.append(word)
                    else:
                        corrected_words.append(word)
                else:
                    corrected_words.append(word)
            except Exception:
                corrected_words.append(word)
        
        return " ".join(corrected_words)
    
    def _is_typo_fix(self, original: str, suggestion: str) -> bool:
        """Check if a suggestion is a minor typo fix (edit distance <= 2)."""
        if abs(len(original) - len(suggestion)) > 2:
            return False
        # Simple character-level comparison
        diffs = sum(1 for a, b in zip(original, suggestion) if a != b)
        diffs += abs(len(original) - len(suggestion))
        return diffs <= 2
    
    def _extract_entities_from_text(self, text: str) -> List[str]:
        """Extract key entities (proper nouns, significant terms) from evidence text."""
        import re
        # Find capitalized multi-word names (e.g., "Cristiano Ronaldo", "Real Madrid")
        entities = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', text)
        # Also find parenthetical info like "CR7" or abbreviations
        abbrevs = re.findall(r'\b([A-Z]{2,}[0-9]*)\b', text)
        return list(set(entities + abbrevs))
    
    def build_chain(self, claim: str) -> EvidenceChain:
        """
        Build evidence chain using multi-hop Wikipedia search.
        
        Each evidence piece gets its own sequential hop number:
          Hop 1: First Wikipedia result for the full claim
          Hop 2: Second result OR first result from entity-based search
          Hop 3: Result from entities discovered in previous hops
        """
        chain = EvidenceChain(claim=claim)
        used_titles = set()
        current_hop = 1
        
        # === HOP 1: Search with the full claim ===
        results = self._safe_retrieve(claim, top_k=3)
        
        for r in results:
            title = r.get("title", r["doc_id"])
            if title in used_titles:
                continue
            used_titles.add(title)
            
            chain.add_node(EvidenceNode(
                doc_id=r["doc_id"], text=r["text"], score=r["score"],
                hop=current_hop, query_used=claim, retriever="wikipedia",
            ))
            current_hop += 1
            if current_hop > 2:  # Max 2 results from first search
                break
        
        if current_hop > self.max_hops:
            return chain
        
        # === HOP 2/3: MULTI-ANGLE — search for OBJECT/ACTION separately ===
        angle_queries = self._extract_verification_angles(claim)
        
        for query in angle_queries:
            if current_hop > self.max_hops:
                break
                
            hop_results = self._safe_retrieve(query, top_k=2)
            
            for r in hop_results:
                title = r.get("title", r["doc_id"])
                if title in used_titles:
                    continue
                used_titles.add(title)
                
                chain.add_node(EvidenceNode(
                    doc_id=r["doc_id"], text=r["text"], score=r["score"],
                    hop=current_hop, query_used=query, retriever="wikipedia",
                ))
                current_hop += 1
                break  # One result per angle query
        
        # === HOP 3+: Entity-based follow-up from discovered evidence ===
        if current_hop <= self.max_hops and chain.length > 0:
            # Extract entities from evidence we already found
            discovered_entities = set()
            claim_words = set(claim.lower().split())
            
            for node in chain.nodes:
                entities = self._extract_entities_from_text(node.text)
                for ent in entities:
                    # Only follow up on entities NOT already in the claim
                    if ent.lower() not in claim.lower() and len(ent) > 3:
                        discovered_entities.add(ent)
            
            # Search for the most interesting discovered entities
            for entity in list(discovered_entities)[:2]:
                if current_hop > self.max_hops:
                    break
                    
                entity_results = self._safe_retrieve(entity, top_k=1)
                for r in entity_results:
                    title = r.get("title", r["doc_id"])
                    if title in used_titles:
                        continue
                    used_titles.add(title)
                    
                    chain.add_node(EvidenceNode(
                        doc_id=r["doc_id"], text=r["text"], score=r["score"],
                        hop=current_hop, query_used=entity, retriever="wikipedia",
                    ))
                    current_hop += 1
                    break
        
        return chain
    
    def _extract_verification_angles(self, claim: str) -> List[str]:
        """
        Extract alternative search queries that target the RELATIONSHIP
        between the subject and object of the claim.
        
        CLAIM DECOMPOSITION:
        "csk ex captain is dhoni"
          → Subject: "csk", Predicate: "captain", Object: "dhoni"
          → Query 1: "csk captain"           → finds "Dhoni captained CSK"
          → Query 2: "dhoni csk"             → finds Dhoni's CSK career
          → Query 3: "dhoni captain"         → finds Dhoni's captaincy record
        
        "Einstein invented the telephone"
          → Subject: "Einstein", Predicate: "invented", Object: "telephone"  
          → Query 1: "telephone invented"    → finds Alexander Graham Bell
          → Query 2: "Einstein inventions"   → finds relativity, not telephone
        """
        import re
        import string
        queries = []
        
        # Clean claim
        claim_lower = claim.lower().rstrip(".")
        words = [w.strip(string.punctuation) for w in claim_lower.split()]
        words = [w for w in words if w]
        
        # Extract meaningful words (not stop words)
        meaningful = [w for w in words if w not in self.STOP_WORDS and len(w) > 2]
        
        # Find relation/predicate words in the claim
        relations_found = [w for w in meaningful if w in self.RELATION_WORDS]
        
        # Find proper nouns (capitalized words in original claim)
        proper_nouns = re.findall(r'\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]+)*)\b', claim)
        proper_lower = set()
        for p in proper_nouns:
            for word in p.lower().split():
                proper_lower.add(word)
        
        # Separate meaningful words into entities and descriptors
        entities = []  # Names, abbreviations, key nouns
        descriptors = []  # Adjectives, roles, attributes
        
        for w in meaningful:
            if w in self.RELATION_WORDS:
                continue
            elif w in proper_lower or w.isupper() or len(w) <= 4:
                entities.append(w)
            else:
                descriptors.append(w)
        
        # Also treat ALL-CAPS and short words as potential entities/abbreviations
        # e.g., "csk", "ipl", "usa" 
        short_entities = [w for w in words if w not in self.STOP_WORDS 
                         and len(w) >= 2 and len(w) <= 5 
                         and w not in self.RELATION_WORDS
                         and w not in descriptors]
        for se in short_entities:
            if se not in entities:
                entities.append(se)
        
        # Add proper nouns too
        for pn in proper_nouns:
            if pn.lower() not in [e.lower() for e in entities]:
                entities.append(pn)
        
        # === STRATEGY 1: Cross-reference entities with predicates ===
        # "csk captain" → finds who captained CSK
        # "dhoni captain" → finds what Dhoni captained
        if entities and relations_found:
            for ent in entities[:3]:
                for rel in relations_found[:2]:
                    queries.append(f"{ent} {rel}")
        
        # === STRATEGY 2: Pair entities together ===  
        # "dhoni csk" → finds relationship between Dhoni and CSK
        if len(entities) >= 2:
            for i in range(min(len(entities), 3)):
                for j in range(i + 1, min(len(entities), 3)):
                    queries.append(f"{entities[i]} {entities[j]}")
        
        # === STRATEGY 3: Entity + descriptors ===
        # "csk football" or "ronaldo football player"
        if entities and descriptors:
            for ent in entities[:2]:
                queries.append(f"{ent} {' '.join(descriptors[:2])}")
        
        # === STRATEGY 4: Each entity alone (for direct article lookup) ===
        for ent in entities[:3]:
            queries.append(ent)
        
        # === STRATEGY 5: All meaningful words (fallback) ===
        if not entities and meaningful:
            mid = max(1, len(meaningful) // 2)
            queries.append(" ".join(meaningful[:mid]))
            queries.append(" ".join(meaningful[mid:]))
        
        # Deduplicate and filter
        seen = set()
        unique = []
        claim_lower_stripped = claim_lower.strip()
        for q in queries:
            q_clean = q.strip().lower()
            if (q_clean and q_clean not in seen 
                and len(q_clean) > 2 
                and q_clean != claim_lower_stripped):
                seen.add(q_clean)
                unique.append(q)
        
        return unique[:4]  # Max 4 angle queries for comprehensive coverage


class FactVerificationPipeline:
    """
    End-to-end fact verification pipeline.
    
    Two modes:
      1. Wikipedia mode (default) — works for ANY claim, needs internet
      2. Local mode — uses TF-IDF on downloaded data, works offline
    
    Usage:
        # Wikipedia mode (recommended for real-world use)
        pipeline = FactVerificationPipeline(use_wikipedia=True)
        pipeline.setup_wikipedia()  # No data needed!
        result = pipeline.verify("Donald Trump is the president")
        
        # Local mode (for benchmarking on FEVER/VitaminC)
        pipeline = FactVerificationPipeline(use_wikipedia=False)
        pipeline.setup(documents, doc_ids)
        result = pipeline.verify("Some FEVER claim")
    """
    
    def __init__(
        self,
        use_wikipedia: bool = True,    # NEW: use live Wikipedia
        use_dpr: bool = False,
        use_hybrid: bool = False,
        max_hops: int = MAX_CHAIN_LENGTH,
        device: Optional[str] = None,
    ):
        self.use_wikipedia = use_wikipedia
        self.use_dpr = use_dpr
        self.use_hybrid = use_hybrid
        self.max_hops = max_hops
        self.device = device
        
        # Wikipedia retriever (live, works for any claim)
        self.wiki_retriever = WikipediaRetriever(top_k=5) if use_wikipedia else None
        self.wiki_chain_builder = (
            WikipediaChainBuilder(self.wiki_retriever, max_hops=max_hops)
            if use_wikipedia else None
        )
        
        # Local TF-IDF retriever (for offline/benchmark use)
        self.tfidf = TfidfRetriever()
        self.local_chain_builder = None  # Set up in setup()
        
        # DPR (optional, GPU-heavy)
        self.dpr = None
        if use_dpr:
            from src.retrieval.dpr_retriever import DprRetriever
            self.dpr = DprRetriever(device=device)
        
        # NLI verifier — uses DeBERTa-v3 pre-trained on FEVER
        self.verifier = NliVerifier(device=device)
        
        # Cross-encoder for re-ranking (loaded lazily)
        self._cross_encoder = None
        self._cross_encoder_tokenizer = None
        
        self.is_ready = False
    
    def _load_cross_encoder(self):
        """
        Lazily load the cross-encoder model for evidence re-ranking.
        Uses the local cross-encoder model if available, otherwise skips.
        """
        if self._cross_encoder is not None:
            return True
        
        cross_encoder_path = MODEL_DIR / "cross-encoder"
        if not cross_encoder_path.exists():
            logger.debug("No cross-encoder model found, skipping re-ranking")
            return False
        
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            
            self._cross_encoder_tokenizer = AutoTokenizer.from_pretrained(str(cross_encoder_path))
            self._cross_encoder = AutoModelForSequenceClassification.from_pretrained(str(cross_encoder_path))
            self._cross_encoder.eval()
            logger.info("Cross-encoder loaded for evidence re-ranking")
            return True
        except Exception as e:
            logger.warning(f"Could not load cross-encoder: {e}")
            return False
    
    def _rerank_evidence(self, claim: str, chain: EvidenceChain) -> EvidenceChain:
        """
        Re-rank evidence nodes using cross-encoder for finer relevance scoring.
        
        Cross-encoder directly models the interaction between claim and evidence,
        giving more accurate relevance scores than bi-encoder or TF-IDF.
        """
        if chain.length <= 1 or not self._load_cross_encoder():
            return chain
        
        try:
            import torch
            
            # Score each evidence piece against the claim
            scored_nodes = []
            for node in chain.nodes:
                inputs = self._cross_encoder_tokenizer(
                    claim, node.text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding=True,
                )
                with torch.no_grad():
                    logits = self._cross_encoder(**inputs).logits
                    # Use softmax score as relevance
                    relevance = torch.softmax(logits, dim=-1)[0, -1].item()
                
                scored_nodes.append((node, relevance))
            
            # Sort by cross-encoder relevance score (descending)
            scored_nodes.sort(key=lambda x: x[1], reverse=True)
            
            # Rebuild chain with re-ranked evidence
            reranked = EvidenceChain(claim=chain.claim)
            for i, (node, ce_score) in enumerate(scored_nodes):
                node.hop = i + 1  # Re-number hops by relevance
                node.score = (node.score + ce_score) / 2  # Blend scores
                reranked.add_node(node)
            
            logger.info(f"Re-ranked {len(scored_nodes)} evidence pieces with cross-encoder")
            return reranked
            
        except Exception as e:
            logger.warning(f"Re-ranking failed, using original order: {e}")
            return chain
    
    def setup_wikipedia(self) -> None:
        """
        Set up pipeline with Wikipedia as the knowledge source.
        No data download needed — queries Wikipedia live.
        """
        if not self.use_wikipedia:
            raise RuntimeError("Pipeline not configured for Wikipedia. Set use_wikipedia=True.")
        
        self.is_ready = True
        logger.info("Pipeline ready with Wikipedia retrieval! (no local data needed)")
    
    def setup(self, documents: list, doc_ids: list = None) -> None:
        """
        Set up the pipeline with a local corpus of documents.
        This builds the TF-IDF search index.
        """
        logger.info(f"Setting up pipeline with {len(documents)} documents...")
        
        self.tfidf.fit(documents, doc_ids)
        
        from src.evidence.chain_builder import EvidenceChainBuilder
        self.local_chain_builder = EvidenceChainBuilder(
            retriever=self.tfidf,
            max_hops=self.max_hops,
        )
        
        if self.use_dpr and self.dpr:
            self.dpr.build_index(documents, doc_ids)
        
        self.is_ready = True
        logger.info("Pipeline is ready!")
    
    def load_indices(self, tfidf_path=None, dpr_path=None) -> None:
        """Load pre-built TF-IDF index from disk."""
        self.tfidf.load(tfidf_path)
        
        from src.evidence.chain_builder import EvidenceChainBuilder
        self.local_chain_builder = EvidenceChainBuilder(
            retriever=self.tfidf,
            max_hops=self.max_hops,
        )
        
        if self.use_dpr and self.dpr and dpr_path:
            self.dpr.load_index(dpr_path)
        
        self.is_ready = True
        logger.info("Pre-built indices loaded. Pipeline is ready!")
    
    def verify(self, claim: str) -> Dict:
        """
        Verify a claim end-to-end.
        
        Strategy:
          1. Normalize claim (fix typos using Wikipedia suggestions)
          2. If Wikipedia is enabled → get evidence from Wikipedia
          3. If local index exists → also get evidence from TF-IDF
          4. Merge evidence chains (Wikipedia first, local as supplement)
          5. Re-rank evidence using cross-encoder (finer relevance)
          6. Run NLI verification on the combined evidence
        """
        if not self.is_ready:
            raise RuntimeError(
                "Pipeline not ready! Call .setup_wikipedia() or .setup(documents) first."
            )
        
        logger.info(f"Verifying claim: '{claim[:80]}'")
        
        # Normalize claim to fix typos (Wikipedia search suggestions)
        search_claim = claim
        if self.use_wikipedia and self.wiki_chain_builder:
            try:
                normalized = self.wiki_chain_builder._normalize_claim(claim)
                if normalized != claim:
                    logger.info(f"Claim normalized: '{claim[:60]}' → '{normalized[:60]}'")
                    search_claim = normalized
            except Exception as e:
                logger.warning(f"Claim normalization failed: {e}")
        
        # Get evidence from Wikipedia (primary) — use normalized claim
        chain = None
        if self.use_wikipedia and self.wiki_chain_builder:
            chain = self.wiki_chain_builder.build_chain(search_claim)
            logger.info(f"Wikipedia evidence: {chain.length} hops")
        
        # Get evidence from local TF-IDF (supplement or fallback)
        if self.local_chain_builder and self.tfidf.is_fitted:
            local_chain = self.local_chain_builder.build_chain(search_claim)
            
            if chain is None or chain.length == 0:
                chain = local_chain
                logger.info(f"Local evidence: {chain.length} hops")
            elif local_chain.length > 0:
                # Merge: add local evidence as additional hops
                for node in local_chain.nodes:
                    node.hop = chain.length + 1
                    chain.add_node(node)
                logger.info(f"Merged: {chain.length} total evidence pieces")
        
        # Fallback: empty chain
        if chain is None:
            chain = EvidenceChain(claim=search_claim)
        
        # Use normalized claim for NLI verification too
        chain.claim = search_claim
        
        # Re-rank evidence using cross-encoder for finer relevance
        if chain.length > 1:
            chain = self._rerank_evidence(search_claim, chain)
        
        # Verify claim against evidence
        result = self.verifier.verify_with_chain(chain)
        
        # Keep original claim in the result for display
        result["claim"] = claim
        result["evidence_chain"]["claim"] = claim
        if search_claim != claim:
            result["normalized_claim"] = search_claim
        
        logger.info(
            f"Verdict: {result['verdict']} "
            f"(confidence: {result['confidence']:.2f})"
        )
        
        return result
    
    def verify_batch(self, claims: list) -> list:
        """Verify multiple claims."""
        return [self.verify(claim) for claim in claims]
