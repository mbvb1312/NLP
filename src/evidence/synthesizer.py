"""
Evidence Synthesizer
====================
Sits between retrieval and NLI to transform raw Wikipedia paragraphs
into focused, cross-referenced evidence the NLI model can reason about.

THE PROBLEM:
  Raw retrieval returns full Wikipedia intro paragraphs. For a claim like
  "CSK ex captain is Dhoni":
    - CSK article: 500 words about the team, stadium, founding year...
    - Dhoni article: 500 words about his career, batting style...
  
  The NLI model sees 1000 words of noise with maybe 2 relevant sentences
  buried inside. It can't cross-reference because the connection isn't
  explicit.

THE SOLUTION:
  1. EXTRACT:   Pull only sentences mentioning claim entities
  2. INTERLINK: Explicitly connect facts across documents  
  3. DECOMPOSE: Break complex claims into verifiable sub-claims
  4. SYNTHESIZE: Create focused evidence the NLI model can reason about

EXAMPLE:
  Claim: "CSK ex captain is Dhoni"
  
  Raw evidence (1000 words) → Synthesized evidence:
    "Chennai Super Kings (CSK) is a cricket team in the IPL.
     Mahendra Singh Dhoni is an Indian cricketer and was the captain of
     the Indian cricket team. He has captained the most international
     matches. CSK is captained by Dhoni."
  
  Now the NLI model can clearly see: CSK + captain + Dhoni = SUPPORTS
"""

import re
import string
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass

from loguru import logger

from src.evidence.chain_builder import EvidenceChain, EvidenceNode


@dataclass
class SynthesizedEvidence:
    """Result of evidence synthesis."""
    # Focused evidence for NLI (relevant sentences only)
    focused_evidence: str
    # Cross-referenced evidence (entities linked across documents)
    cross_referenced: str
    # Sub-claims extracted from the main claim
    sub_claims: List[str]
    # Per sub-claim evidence
    sub_claim_evidence: Dict[str, str]
    # Relevant sentences extracted per document
    relevant_sentences: Dict[str, List[str]]


class EvidenceSynthesizer:
    """
    Transforms raw retrieved evidence into focused, cross-referenced
    evidence that the NLI model can actually reason about.
    """
    
    # Sentence-ending patterns
    SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    
    # Common stop words for entity extraction
    STOP_WORDS = {
        "the", "a", "an", "is", "was", "are", "were", "has", "have",
        "had", "be", "been", "being", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "shall", "can",
        "in", "on", "at", "by", "for", "with", "from", "to", "of",
        "and", "or", "but", "not", "that", "this", "it", "its",
        "also", "who", "which", "what", "where", "when", "how",
        "very", "most", "more", "than", "only", "just", "about",
        "he", "she", "they", "his", "her", "their", "him",
    }
    
    # Relationship indicators
    RELATION_INDICATORS = {
        "captain", "captained", "captains",
        "player", "played", "plays", "playing",
        "founded", "founder", "founded",
        "created", "creator", "creates",
        "invented", "inventor", "invents",
        "directed", "director", "directs",
        "president", "leader", "head", "chief",
        "born", "died", "married",
        "won", "winner", "winning",
        "member", "part", "belongs",
        "located", "based", "situated",
        "wrote", "author", "written",
        "coached", "coach", "manages", "manager",
        "owner", "owns", "owned",
        "starred", "starring", "acted",
    }
    
    def synthesize(self, claim: str, chain: EvidenceChain) -> SynthesizedEvidence:
        """
        Main synthesis pipeline.
        
        1. Extract claim entities
        2. Extract relevant sentences from each evidence piece
        3. Cross-reference entities across documents
        4. Decompose claim into sub-claims
        5. Build synthesized evidence
        """
        if chain.length == 0:
            return SynthesizedEvidence(
                focused_evidence="",
                cross_referenced="",
                sub_claims=[claim],
                sub_claim_evidence={},
                relevant_sentences={},
            )
        
        # Step 1: Extract entities from the claim
        claim_entities = self._extract_claim_entities(claim)
        logger.debug(f"Claim entities: {claim_entities}")
        
        # Step 2: Extract relevant sentences from each evidence piece
        relevant_per_doc = {}
        all_relevant_sentences = []
        
        for node in chain.nodes:
            sentences = self._split_sentences(node.text)
            relevant = self._filter_relevant_sentences(
                sentences, claim_entities, claim
            )
            relevant_per_doc[node.doc_id] = relevant
            all_relevant_sentences.extend(relevant)
        
        # If no relevant sentences found, use first sentence of each doc
        if not all_relevant_sentences:
            for node in chain.nodes:
                sentences = self._split_sentences(node.text)
                if sentences:
                    all_relevant_sentences.append(sentences[0])
                    relevant_per_doc[node.doc_id] = [sentences[0]]
        
        # Step 3: Cross-reference entities across documents
        cross_ref = self._cross_reference(
            claim, claim_entities, chain, relevant_per_doc
        )
        
        # Step 4: Decompose claim into sub-claims
        sub_claims = self._decompose_claim(claim, claim_entities)
        
        # Step 5: Map evidence to sub-claims
        sub_claim_evidence = self._map_evidence_to_subclaims(
            sub_claims, all_relevant_sentences, chain
        )
        
        # Step 6: Build focused evidence string
        focused = self._build_focused_evidence(
            all_relevant_sentences, cross_ref
        )
        
        return SynthesizedEvidence(
            focused_evidence=focused,
            cross_referenced=cross_ref,
            sub_claims=sub_claims,
            sub_claim_evidence=sub_claim_evidence,
            relevant_sentences=relevant_per_doc,
        )
    
    def _extract_claim_entities(self, claim: str) -> Set[str]:
        """
        Extract key entities from the claim for sentence filtering.
        
        "csk ex captain is dhoni" → {"csk", "captain", "dhoni"}
        "Einstein invented the telephone" → {"einstein", "invented", "telephone"}
        """
        entities = set()
        
        # Get all meaningful words
        words = claim.lower().split()
        for w in words:
            clean = w.strip(string.punctuation)
            if clean and clean not in self.STOP_WORDS and len(clean) > 1:
                entities.add(clean)
        
        # Also find proper nouns (capitalized in original)
        proper = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', claim)
        for p in proper:
            entities.add(p.lower())
        
        # Find abbreviations
        abbrevs = re.findall(r'\b([A-Z]{2,}[0-9]*)\b', claim)
        for a in abbrevs:
            entities.add(a.lower())
        
        return entities
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Handle common abbreviations that shouldn't be split points
        text = re.sub(r'\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|etc)\.\s', r'\1PERIOD ', text)
        
        sentences = self.SENTENCE_SPLIT.split(text)
        
        # Restore periods
        sentences = [s.replace('PERIOD', '.').strip() for s in sentences]
        
        # Filter out very short or empty sentences
        return [s for s in sentences if len(s) > 20]
    
    def _filter_relevant_sentences(
        self,
        sentences: List[str],
        claim_entities: Set[str],
        claim: str,
    ) -> List[str]:
        """
        Filter sentences to keep only those mentioning claim entities.
        
        A sentence is relevant if it mentions at least one claim entity.
        Sentences mentioning MORE entities get higher priority.
        """
        scored_sentences = []
        
        for sent in sentences:
            sent_lower = sent.lower()
            # Count how many claim entities this sentence mentions
            entity_hits = 0
            relation_hits = 0
            
            for entity in claim_entities:
                if entity in sent_lower:
                    entity_hits += 1
                # Also check for partial matches (e.g., "csk" matches "CSK")
                if len(entity) >= 3 and entity in sent_lower:
                    entity_hits += 0.5
            
            # Check for relationship indicators
            for rel in self.RELATION_INDICATORS:
                if rel in sent_lower:
                    relation_hits += 1
            
            # Score: entities matter most, relations are a bonus
            score = entity_hits * 2 + relation_hits
            
            if score > 0:
                scored_sentences.append((score, sent))
        
        # Sort by score (most relevant first)
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        
        # Return top sentences (max 4 per document to keep evidence focused)
        return [sent for _, sent in scored_sentences[:4]]
    
    def _cross_reference(
        self,
        claim: str,
        claim_entities: Set[str],
        chain: EvidenceChain,
        relevant_per_doc: Dict[str, List[str]],
    ) -> str:
        """
        Create cross-referenced evidence by explicitly connecting
        entities across different documents.
        
        For "csk ex captain is dhoni":
          - Doc 1 (CSK): mentions "Chennai Super Kings", "IPL", "cricket"
          - Doc 2 (Dhoni): mentions "Dhoni", "captain", "cricket"
          - Cross-ref: "According to Wikipedia, Chennai Super Kings (CSK)
            is a cricket team. Separately, Dhoni is described as a captain
            who has captained [team]."
        
        The key insight: we look for SHARED entities between documents
        that aren't in the claim itself. These are the "bridges".
        """
        if len(relevant_per_doc) < 2:
            # Can't cross-reference with only one document
            all_sents = []
            for sents in relevant_per_doc.values():
                all_sents.extend(sents)
            return " ".join(all_sents)
        
        # Find entities in each document
        doc_entities = {}
        for doc_id, sentences in relevant_per_doc.items():
            doc_text = " ".join(sentences).lower()
            entities = set()
            # Find capitalized words/phrases
            for sent in sentences:
                found = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', sent)
                for f in found:
                    entities.add(f.lower())
                # Also find abbreviations
                abbrevs = re.findall(r'\b([A-Z]{2,})\b', sent)
                for a in abbrevs:
                    entities.add(a.lower())
            doc_entities[doc_id] = entities
        
        # Find BRIDGE entities: entities shared across documents
        doc_ids = list(doc_entities.keys())
        bridge_entities = set()
        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                shared = doc_entities[doc_ids[i]] & doc_entities[doc_ids[j]]
                # Remove claim entities (we already know about those)
                shared -= claim_entities
                bridge_entities |= shared
        
        # Build cross-referenced evidence
        parts = []
        
        # Add relevant sentences from each document with source labels
        for doc_id, sentences in relevant_per_doc.items():
            if sentences:
                # Clean doc_id for display
                source = doc_id.replace("wiki_", "").replace("_", " ")
                for sent in sentences[:3]:  # Max 3 sentences per doc
                    parts.append(f"[{source}] {sent}")
        
        # Add explicit bridge statement if we found shared entities
        if bridge_entities:
            bridge_list = ", ".join(list(bridge_entities)[:3])
            parts.append(
                f"[Cross-reference] These sources share mentions of: {bridge_list}"
            )
        
        return " ".join(parts)
    
    def _decompose_claim(
        self, claim: str, claim_entities: Set[str]
    ) -> List[str]:
        """
        Break a complex claim into simpler sub-claims that can each
        be verified independently.
        
        "csk ex captain is dhoni"
          → ["Dhoni is associated with CSK",
             "Dhoni was captain of CSK"]
        
        "Einstein invented the telephone"
          → ["Einstein is an inventor",
             "The telephone was invented by Einstein"]
        """
        sub_claims = [claim]  # Always include the original
        
        claim_lower = claim.lower().strip().rstrip(".")
        words = [w.strip(string.punctuation) for w in claim_lower.split()]
        words = [w for w in words if w]
        
        # Find entities and relations in the claim
        entities = [w for w in words 
                   if w not in self.STOP_WORDS and len(w) > 1
                   and w not in self.RELATION_INDICATORS]
        
        relations = [w for w in words if w in self.RELATION_INDICATORS]
        
        if len(entities) >= 2 and relations:
            # Create sub-claims connecting each entity pair through the relation
            for rel in relations[:2]:
                for i, ent1 in enumerate(entities):
                    for ent2 in entities[i+1:]:
                        sub_claims.append(f"{ent1} {rel} {ent2}")
                        sub_claims.append(f"{ent2} {rel} {ent1}")
        elif len(entities) >= 2:
            # No explicit relation — create association sub-claims
            for i, ent1 in enumerate(entities):
                for ent2 in entities[i+1:]:
                    sub_claims.append(f"{ent1} {ent2}")
        
        # Deduplicate
        seen = set()
        unique = []
        for sc in sub_claims:
            sc_clean = sc.lower().strip()
            if sc_clean not in seen:
                seen.add(sc_clean)
                unique.append(sc)
        
        return unique[:4]  # Max 4 sub-claims
    
    def _map_evidence_to_subclaims(
        self,
        sub_claims: List[str],
        all_sentences: List[str],
        chain: EvidenceChain,
    ) -> Dict[str, str]:
        """Map relevant evidence sentences to each sub-claim."""
        result = {}
        
        for sc in sub_claims:
            sc_words = set(sc.lower().split()) - self.STOP_WORDS
            matched = []
            
            for sent in all_sentences:
                sent_lower = sent.lower()
                hits = sum(1 for w in sc_words if w in sent_lower)
                if hits > 0:
                    matched.append((hits, sent))
            
            matched.sort(key=lambda x: x[0], reverse=True)
            result[sc] = " ".join([s for _, s in matched[:3]])
        
        return result
    
    def _build_focused_evidence(
        self,
        relevant_sentences: List[str],
        cross_referenced: str,
    ) -> str:
        """
        Build the final focused evidence string for NLI.
        
        This is what the NLI model actually sees — focused, relevant
        sentences instead of full Wikipedia paragraphs.
        """
        # Use cross-referenced evidence as the primary input
        if cross_referenced:
            # Truncate to fit model context (512 tokens ≈ 800 chars)
            return cross_referenced[:800]
        
        # Fallback to relevant sentences
        return " ".join(relevant_sentences)[:800]
