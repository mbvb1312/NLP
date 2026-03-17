"""
Evidence Chain Builder — Multi-Hop Retrieval
==============================================
Connects multiple pieces of evidence to verify complex claims.

HOW THIS MULTI-HOP ACTUALLY WORKS (step by step):

1. HOP 1 — Search with the FULL original claim
   → Find the most relevant document
   → Extract NEW entities/info from that document

2. HOP 2 — Search with a FOCUSED query built from:
   → Entities found in hop 1 that WEREN'T in the original claim
   → Parts of the claim NOT yet covered by evidence
   → This finds DIFFERENT, COMPLEMENTARY evidence

3. HOP 3 — Same logic, finds even more evidence

Example walkthrough:
  Claim: "The director of Titanic also directed Avatar"
  
  Hop 1 query: "The director of Titanic also directed Avatar"
  Hop 1 result: "Titanic is a 1997 film directed by James Cameron"
  Extracted NEW info: "James Cameron" (not in original claim!)
  
  Hop 2 query: "James Cameron Avatar directed"  ← FOCUSED on missing piece
  Hop 2 result: "Avatar is a 2009 film directed by James Cameron"
  
  Now we have BOTH pieces → chain them → verify!
"""

from typing import List, Dict, Optional, Set
from dataclasses import dataclass, field
import re

import numpy as np
from loguru import logger

from src.config import MAX_CHAIN_LENGTH, CHAIN_SIMILARITY_THRESHOLD


@dataclass
class EvidenceNode:
    """A single piece of evidence in the chain."""
    doc_id: str
    text: str
    score: float
    hop: int
    query_used: str
    retriever: str = "unknown"


@dataclass
class EvidenceChain:
    """A chain of evidence pieces leading to a verdict."""
    claim: str
    nodes: List[EvidenceNode] = field(default_factory=list)
    total_score: float = 0.0
    
    def add_node(self, node: EvidenceNode):
        self.nodes.append(node)
        self.total_score = sum(n.score for n in self.nodes) / len(self.nodes)
    
    @property
    def length(self) -> int:
        return len(self.nodes)
    
    @property
    def evidence_texts(self) -> List[str]:
        return [node.text for node in self.nodes]
    
    @property
    def combined_evidence(self) -> str:
        return " ".join(self.evidence_texts)
    
    def to_dict(self) -> Dict:
        return {
            "claim": self.claim,
            "evidence_chain": [
                {
                    "hop": node.hop,
                    "doc_id": node.doc_id,
                    "text": node.text,
                    "score": round(node.score, 4),
                    "query_used": node.query_used,
                }
                for node in self.nodes
            ],
            "chain_length": self.length,
            "average_score": round(self.total_score, 4),
        }


class EvidenceChainBuilder:
    """
    Builds evidence chains through multi-hop retrieval.
    
    The KEY difference from single-hop:
    - Single-hop: Search once with the claim, done.
    - Multi-hop: Search, extract NEW info, search AGAIN with new info,
                 building a CHAIN of connected evidence.
    """
    
    def __init__(
        self,
        retriever,
        max_hops: int = MAX_CHAIN_LENGTH,
        similarity_threshold: float = CHAIN_SIMILARITY_THRESHOLD,
        top_k_per_hop: int = 10,
        nli_model=None
    ):
        self.retriever = retriever
        self.max_hops = max_hops
        self.similarity_threshold = similarity_threshold
        self.top_k_per_hop = top_k_per_hop
        self.nli_model = nli_model
    
    def build_chain(self, claim: str) -> EvidenceChain:
        """
        Build an evidence chain for a claim through multi-hop retrieval.
        
        Strategy:
        - Hop 1: Use original claim as query
        - Hop 2+: Use entities DISCOVERED in previous hops to form
                   NEW queries that find DIFFERENT evidence
        """
        chain = EvidenceChain(claim=claim)
        used_doc_ids: Set[str] = set()
        claim_entities = set(e.lower() for e in self._extract_entities(claim))
        
        # ===== HOP 1: Search with the original claim =====
        logger.debug(f"Hop 1: Searching with original claim")
        results = self.retriever.retrieve(claim, top_k=self.top_k_per_hop)
        
        if not results:
            return chain
        
        # Take best result (even if below threshold for hop 1 — we always want at least 1)
        best = results[0]
        
        if best["score"] < self.similarity_threshold:
            logger.debug(f"Hop 1: Best score {best['score']:.4f} below threshold, but adding anyway (first hop)")
        
        node = EvidenceNode(
            doc_id=best["doc_id"],
            text=best["text"],
            score=best["score"],
            hop=1,
            query_used=claim,
            retriever=best.get("retriever", "unknown")
        )
        chain.add_node(node)
        used_doc_ids.add(best["doc_id"])
        
        logger.debug(f"Hop 1: Found → '{best['text'][:80]}...'")
        
        # ===== HOP 2+: Multi-hop — use discovered info for NEW queries =====
        for hop in range(2, self.max_hops + 1):
            # Generate NEW, FOCUSED queries based on what we've learned
            new_queries = self._generate_hop_queries(claim, chain, claim_entities)
            
            if not new_queries:
                logger.debug(f"Hop {hop}: No new queries to try. Stopping.")
                break
            
            found_new_evidence = False
            
            for query in new_queries:
                logger.debug(f"Hop {hop}: Trying query: '{query}'")
                
                results = self.retriever.retrieve(query, top_k=self.top_k_per_hop)
                
                # Filter: not already used + above threshold
                new_results = [
                    r for r in results
                    if r["doc_id"] not in used_doc_ids
                    and r["score"] >= self.similarity_threshold
                ]
                
                if not new_results:
                    continue
                
                # Find best result that adds NEW information
                for candidate in new_results:
                    if self._is_new_information(candidate["text"], chain):
                        node = EvidenceNode(
                            doc_id=candidate["doc_id"],
                            text=candidate["text"],
                            score=candidate["score"],
                            hop=hop,
                            query_used=query,
                            retriever=candidate.get("retriever", "unknown")
                        )
                        chain.add_node(node)
                        used_doc_ids.add(candidate["doc_id"])
                        found_new_evidence = True
                        
                        logger.debug(
                            f"Hop {hop}: Found NEW evidence → "
                            f"'{candidate['text'][:80]}...'"
                        )
                        break
                
                if found_new_evidence:
                    break  # Move to next hop
            
            if not found_new_evidence:
                logger.debug(f"Hop {hop}: No new useful evidence found. Chain complete.")
                break
        
        logger.info(
            f"Chain built: {chain.length} hops for: '{claim[:60]}...'"
        )
        return chain
    
    def _generate_hop_queries(
        self,
        claim: str,
        chain: EvidenceChain,
        claim_entities: set
    ) -> List[str]:
        """
        Generate NEW queries for the next hop based on discovered evidence.
        
        KEY IDEA: Find entities in the evidence that are NOT in the original claim.
        These are the "bridge entities" that connect to new evidence.
        
        Example:
          Claim: "The director of Titanic also directed Avatar"
          Evidence: "Titanic is directed by James Cameron"
          
          Claim entities: {titanic, avatar, director, directed}
          Evidence entities: {titanic, james, cameron, 1997, film}
          Bridge entities (NEW): {james, cameron}
          Uncovered claim parts: {avatar}
          
          Queries generated:
            1. "James Cameron Avatar" (bridge + uncovered)
            2. "Cameron Avatar" (bridge + uncovered)
            3. "James Cameron" (bridge entities only)
        """
        queries = []
        
        # Extract entities from ALL evidence found so far
        evidence_entities = set()
        for node in chain.nodes:
            for entity in self._extract_entities(node.text):
                evidence_entities.add(entity.lower())
        
        # BRIDGE entities: in evidence but NOT in original claim
        bridge = evidence_entities - claim_entities
        bridge = {e for e in bridge if len(e) > 2}
        
        # UNCOVERED: in claim but NOT yet in evidence
        uncovered = claim_entities - evidence_entities
        uncovered = {e for e in uncovered if len(e) > 2}
        
        logger.debug(f"  Bridge entities (new discoveries): {bridge}")
        logger.debug(f"  Uncovered claim parts: {uncovered}")
        
        bridge_list = sorted(bridge, key=len, reverse=True)[:4]
        uncovered_list = sorted(uncovered, key=len, reverse=True)[:4]
        
        # Strategy 1: Bridge entity + uncovered claim part
        # "James Cameron" + "Avatar" → "James Cameron Avatar"
        for b in bridge_list:
            for u in uncovered_list:
                queries.append(f"{b} {u}")
        
        # Strategy 2: All bridge entities together
        if len(bridge_list) >= 2:
            queries.append(" ".join(bridge_list[:3]))
        
        # Strategy 3: Uncovered parts alone
        if uncovered_list:
            queries.append(" ".join(uncovered_list[:3]))
        
        # Strategy 4: Last evidence entities + remaining claim words
        if chain.nodes:
            last_ents = self._extract_entities(chain.nodes[-1].text)[:2]
            claim_ents = self._extract_entities(claim)[:2]
            mixed = [e for e in last_ents + claim_ents]
            if mixed:
                queries.append(" ".join(mixed))
        
        # Deduplicate
        seen = set()
        unique = []
        for q in queries:
            q_clean = q.lower().strip()
            if q_clean and q_clean not in seen and len(q_clean) > 3:
                seen.add(q_clean)
                unique.append(q)
        
        return unique[:6]
    
    def _is_new_information(self, new_text: str, chain: EvidenceChain) -> bool:
        """
        Check if new evidence provides DIFFERENT information.
        
        Rejects: hop 1 = "Cameron directed Titanic"
                 hop 2 = "Cameron directed Titanic in 1997" (same thing!)
        
        Accepts: hop 1 = "Cameron directed Titanic"
                 hop 2 = "Cameron directed Avatar" (different!)
        """
        new_words = set(w.lower() for w in new_text.split() if len(w) > 2)
        
        for node in chain.nodes:
            existing_words = set(w.lower() for w in node.text.split() if len(w) > 2)
            
            if not new_words or not existing_words:
                continue
            
            overlap = len(new_words & existing_words)
            total = len(new_words | existing_words)
            
            similarity = overlap / total if total > 0 else 0  # Jaccard similarity
            
            if similarity > 0.6:
                logger.debug(f"  Skipping redundant evidence (similarity={similarity:.2f})")
                return False
        
        return True
    
    def _extract_entities(self, text: str) -> List[str]:
        """
        Extract key entities from text.
        Finds: proper nouns, multi-word names, years.
        """
        skip_words = {
            "the", "a", "an", "this", "that", "it", "he", "she", "they",
            "is", "was", "are", "were", "has", "have", "had", "in", "on",
            "at", "by", "for", "with", "from", "to", "of", "and", "or",
            "also", "both", "who", "which", "what", "where", "when",
            "not", "its", "his", "her", "their", "been", "being",
            "most", "more", "only", "about", "after", "before",
        }
        
        entities = []
        
        # Extract multi-word capitalized phrases ("James Cameron", "Nobel Prize")
        multi_word = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text)
        entities.extend(multi_word)
        
        # Extract single capitalized words (not at sentence start)
        words = text.split()
        for i, word in enumerate(words):
            cleaned = re.sub(r'[.,!?;:\'"()\[\]]', '', word)
            if not cleaned or len(cleaned) <= 1:
                continue
            
            is_sent_start = (i == 0) or (i > 0 and words[i-1].rstrip().endswith(('.', '!', '?')))
            
            if (cleaned[0].isupper()
                and cleaned.lower() not in skip_words
                and not is_sent_start):
                entities.append(cleaned)
        
        # Extract years
        years = re.findall(r'\b(1[89]\d{2}|20[0-2]\d)\b', text)
        entities.extend(years)
        
        # Deduplicate
        seen = set()
        unique = []
        for e in entities:
            if e.lower() not in seen:
                seen.add(e.lower())
                unique.append(e)
        
        return unique
    
    def build_chains(self, claim: str, num_chains: int = 3) -> List[EvidenceChain]:
        """Build multiple evidence chains and return the best ones."""
        chains = []
        
        chain1 = self.build_chain(claim)
        if chain1.length > 0:
            chains.append(chain1)
        
        entities = self._extract_entities(claim)
        for entity in entities[:num_chains - 1]:
            modified_claim = f"{entity} {claim}"
            chain = self.build_chain(modified_claim)
            chain.claim = claim
            if chain.length > 0:
                chains.append(chain)
        
        chains.sort(key=lambda c: c.total_score, reverse=True)
        return chains
