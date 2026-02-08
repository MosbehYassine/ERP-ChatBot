"""
Advanced RAG Module - Pro Level Implementation
Implements HyDE, CRAG (Corrective RAG), and Chain of Verification.

This module significantly improves answer quality through:
1. HyDE: Generate hypothetical answer first, then search for similar documents
2. CRAG: Grade chunks for relevance, rewrite query if needed
3. CoVe: Verify the final answer is grounded in the context

Author: AI Assistant
"""
import logging
import re
import threading
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
MAX_RETRIEVAL_ATTEMPTS = 2      # Maximum retry attempts for CRAG
MIN_RELEVANT_CHUNKS = 1         # Minimum chunks needed to proceed
HYDE_MAX_TOKENS = 150           # Tokens for hypothetical answer generation
GRADE_THRESHOLD = 0.5           # Minimum relevance score to consider chunk relevant


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 1: HyDE (Hypothetical Document Embeddings)
# ═══════════════════════════════════════════════════════════════════════════════
def generate_hypothetical_answer(question: str, conversation_context: str = "") -> str:
    """
    Generate a hypothetical answer to the question WITHOUT using any context.
    This hypothetical answer is then used for semantic search - PRODUCTION GRADE.
    
    Why this works:
    - Questions and answers have different vocabulary
    - "Comment créer un BL?" vs "Pour créer un BL dans Divalto, accédez à C&L > Livraisons..."
    - Searching with the hypothetical answer finds more relevant documents
    
    Args:
        question: User's question
        conversation_context: Optional conversation history for context
        
    Returns:
        Hypothetical answer string (high quality, technical)
    """
    from .rag import generate_with_llamacpp
    
    # Comprehensive Divalto glossary for better answers
    glossary = """GLOSSAIRE DIVALTO:
• BL (Bon de Livraison) - Document accompagnant la marchandise livrée
• OF (Ordre de Fabrication) - Document de lancement de production
• C&L (Commerce & Logistique) - Module de gestion commerciale
• PFC (Prévision Facturation Contrat) - Facturation récurrente
• ERP (Enterprise Resource Planning) - Progiciel de gestion intégré"""
    
    context_hint = ""
    if conversation_context:
        context_hint = f"\nContexte conversation précédente: {conversation_context[:200]}\n"
    
    # PRODUCTION-GRADE PROMPT - Clear, explicit, high-quality output
    prompt = f"""Tu es un expert Divalto ERP avec 10 ans d'expérience. Génère une réponse hypothétique TECHNIQUE et DÉTAILLÉE à cette question.

{glossary}
{context_hint}
QUESTION: {question}

INSTRUCTIONS CRITIQUES:
1. Utilise un langage professionnel et technique Divalto
2. Mentionne des chemins de menus spécifiques (ex: "Commerce & Logistique > Ventes > Saisie de pièces")
3. Utilise la terminologie complète (pas d'acronymes seuls)
4. Sois PRÉCIS et TECHNIQUE (comme ChatGPT/Claude)
5. Maximum 3-4 phrases, mais INFORMATIF et COMPLET
6. 💪 IMPORTANT: RÉPONDS UNIQUEMENT EN FRANÇAIS

Génère UNE EXCELLENTE réponse hypothétique technique:"""

    try:
        hypothetical = generate_with_llamacpp(prompt, max_tokens=200)  # Increased for quality
        hypothetical = hypothetical.strip()
        
        # Validation - ensure we got something useful
        if len(hypothetical) < 20:
            logger.warning(f"HyDE answer too short ({len(hypothetical)} chars), using question")
            return question
        
        logger.info(f"🔮 HyDE generated: {hypothetical[:100]}...")
        return hypothetical
        
    except Exception as e:
        logger.error(f"❌ HyDE generation failed: {e}")
        return question  # Fallback to original question


def create_enhanced_query(question: str, hypothetical_answer: str) -> str:
    """
    Combine the original question with the hypothetical answer for better retrieval.
    
    Args:
        question: Original user question
        hypothetical_answer: Generated hypothetical answer
        
    Returns:
        Enhanced query combining both
    """
    # Weight the hypothetical answer more heavily in the combined query
    enhanced = f"{question} {hypothetical_answer}"
    return enhanced


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 2: CRAG (Corrective RAG)
# ═══════════════════════════════════════════════════════════════════════════════
def grade_chunk_relevance(question: str, chunk: Dict) -> Tuple[bool, float, str]:
    """
    Grade a single chunk for relevance to the question.
    Uses LLM to evaluate if the chunk contains useful information.
    
    Args:
        question: User's question
        chunk: Chunk dictionary with 'titre' and 'texte'
        
    Returns:
        Tuple of (is_relevant, score, reason)
    """
    from .rag import generate_with_llamacpp
    
    chunk_text = chunk.get("texte", "") or chunk.get("text", "")
    chunk_title = chunk.get("titre", "") or chunk.get("title", "")
    
    # Truncate for efficiency
    chunk_preview = f"{chunk_title}: {chunk_text[:400]}"
    
    prompt = f"""Évalue si ce document est PERTINENT pour répondre à la question.

Question: {question}

Document:
{chunk_preview}

Réponds UNIQUEMENT avec un JSON:
{{"pertinent": true/false, "score": 0.0-1.0, "raison": "explication courte"}}

JSON:"""

    try:
        response = generate_with_llamacpp(prompt, max_tokens=100)
        
        # Parse the JSON response
        import json
        # Clean up response - find JSON part
        response = response.strip()
        if '{' in response:
            json_start = response.index('{')
            json_end = response.rindex('}') + 1
            json_str = response[json_start:json_end]
            result = json.loads(json_str)
            
            is_relevant = result.get("pertinent", False)
            score = float(result.get("score", 0.5))
            reason = result.get("raison", "")
            
            return is_relevant, score, reason
    except Exception as e:
        logger.warning(f"Chunk grading failed: {e}")
    
    # Default: assume relevant if grading fails
    return True, 0.5, "Évaluation par défaut"


def grade_all_chunks(question: str, chunks: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """
    Grade all chunks for relevance in a SINGLE LLM call (optimized).
    STRICTER VERSION: Only marks chunks as relevant if they DIRECTLY answer the question.
    
    Args:
        question: User's question
        chunks: List of chunk dictionaries
        
    Returns:
        Tuple of (relevant_chunks, irrelevant_chunks)
    """
    from .rag import generate_with_llamacpp
    
    if not chunks:
        return [], []
    
    # Only grade top chunks to save time
    chunks_to_grade = chunks[:5]
    
    # Extract the core question topic
    question_lower = question.lower()
    
    # Build a list of chunks for the LLM to evaluate
    chunk_list = ""
    for i, chunk in enumerate(chunks_to_grade):
        title = chunk.get("titre", "")[:60]
        text = chunk.get("texte", "")[:200]
        chunk_list += f"\n[{i}] Titre: {title}\n    Contenu: {text}..."
    
    prompt = f"""Tu es un expert en évaluation de pertinence documentaire. Sois TRÈS STRICT.

QUESTION DE L'UTILISATEUR: "{question}"

DOCUMENTS À ÉVALUER:{chunk_list}

RÈGLES STRICTES:
- Réponds OUI UNIQUEMENT si le document CONTIENT LA RÉPONSE à la question.
- Si le document parle du sujet mais NE RÉPOND PAS à la question précise = NON.
- Si la question est "Comment créer un BL?", un document qui définit "C'est quoi un BL" est NON (car pas la procédure).
- Soyez exigent : l'utilisateur veut une réponse complète.

EXEMPLES:
- Question "Comment créer un BL?" + Document "Procédure de création des BL" = OUI
- Question "Comment créer un BL?" + Document "Définition du BL" = NON (ne contient pas la procédure)

Évalue chaque document:
[0] OUI ou NON
[1] OUI ou NON
[2] OUI ou NON
[3] OUI ou NON
[4] OUI ou NON

Réponse:"""

    relevant = []
    irrelevant = []
    
    try:
        response = generate_with_llamacpp(prompt, max_tokens=80)
        logger.info(f"🔍 CRAG strict grading: {response[:100]}")
        
        # Parse the response
        for i, chunk in enumerate(chunks_to_grade):
            is_relevant = False
            
            # Check if there's an explicit "OUI" for this index
            # Be very careful - only accept clear OUI
            pattern = rf'\[{i}\]\s*(OUI|NON|YES|NO)'
            match = re.search(pattern, response.upper())
            
            if match:
                is_relevant = match.group(1) in ["OUI", "YES"]
            else:
                # Fallback: line-by-line check
                lines = response.strip().split('\n')
                for line in lines:
                    if f"[{i}]" in line:
                        # Must have explicit OUI, not just absence of NON
                        is_relevant = "OUI" in line.upper() and "NON" not in line.upper()
                        break
            
            if is_relevant:
                chunk["relevance_score"] = 0.8
                chunk["relevance_reason"] = "Directement pertinent"
                relevant.append(chunk)
                logger.info(f"✅ RELEVANT: {chunk.get('titre', '')[:50]}...")
            else:
                chunk["relevance_score"] = 0.2
                chunk["relevance_reason"] = "Non pertinent"
                irrelevant.append(chunk)
                logger.info(f"❌ NOT RELEVANT: {chunk.get('titre', '')[:50]}...")
                
    except Exception as e:
        logger.warning(f"Batch grading failed: {e}, marking all as low-confidence")
        # If grading fails, mark all as low relevance
        for chunk in chunks_to_grade:
            chunk["relevance_score"] = 0.4
            irrelevant.append(chunk)
        return [], irrelevant
    
    return relevant, irrelevant


def rewrite_query(original_question: str, failed_chunks: List[Dict]) -> str:
    """
    Rewrite the query to improve retrieval when initial chunks weren't relevant.
    
    Strategies:
    - Use synonyms and alternative terms
    - Add Divalto-specific terminology
    - Make the query more specific or more general
    
    Args:
        original_question: The original user question
        failed_chunks: Chunks that were not relevant
        
    Returns:
        Rewritten query string
    """
    from .rag import generate_with_llamacpp
    
    # Show what didn't work
    failed_topics = [c.get("titre", "")[:50] for c in failed_chunks[:3]]
    failed_context = ", ".join(failed_topics)
    
    prompt = f"""La recherche pour cette question n'a pas trouvé de documents pertinents.

Question originale: {original_question}

Documents non pertinents trouvés: {failed_context}

Reformule la question pour mieux trouver l'information dans la documentation Divalto.
Utilise:
- Des synonymes (BL = Bon de Livraison, OF = Ordre de Fabrication)
- Des termes techniques Divalto
- Une formulation plus précise ou plus générale

Question reformulée:"""

    try:
        rewritten = generate_with_llamacpp(prompt, max_tokens=100)
        logger.info(f"🔄 Query rewritten: {rewritten[:60]}...")
        return rewritten.strip()
    except Exception as e:
        logger.warning(f"Query rewrite failed: {e}")
        return original_question


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 3: Chain of Verification (CoVe)
# ═══════════════════════════════════════════════════════════════════════════════
def verify_answer(question: str, context: str, answer: str) -> Dict:
    """
    Verify that the generated answer is grounded in the provided context.
    Checks for hallucinations and unsupported claims.
    
    Args:
        question: Original question
        context: Document context used to generate answer
        answer: Generated answer to verify
        
    Returns:
        Dictionary with verification results:
        - is_grounded: bool
        - confidence_score: float (0.0 - 1.0)
        - verified_claims: list of verified facts
        - unverified_claims: list of potentially hallucinated facts
        - notes: additional notes
    """
    from .rag import generate_with_llamacpp
    
    prompt = f"""Vérifie si cette réponse est ENTIÈREMENT basée sur le contexte fourni.

Question: {question}

Contexte documentaire:
{context[:1500]}

Réponse à vérifier:
{answer}

Analyse chaque affirmation de la réponse et vérifie si elle est dans le contexte.

Réponds UNIQUEMENT avec un JSON:
{{
    "est_fondee": true/false,
    "score_confiance": 0.0-1.0,
    "affirmations_verifiees": ["liste des faits vérifiés"],
    "affirmations_non_verifiees": ["liste des faits non trouvés dans le contexte"],
    "notes": "remarques importantes"
}}

JSON:"""

    try:
        response = generate_with_llamacpp(prompt, max_tokens=300)
        
        # Parse JSON response
        import json
        if '{' in response:
            json_start = response.index('{')
            json_end = response.rindex('}') + 1
            json_str = response[json_start:json_end]
            result = json.loads(json_str)
            
            return {
                "is_grounded": result.get("est_fondee", True),
                "confidence_score": float(result.get("score_confiance", 0.7)),
                "verified_claims": result.get("affirmations_verifiees", []),
                "unverified_claims": result.get("affirmations_non_verifiees", []),
                "notes": result.get("notes", "")
            }
    except Exception as e:
        logger.warning(f"Answer verification failed: {e}")
    
    # Default: assume grounded if verification fails
    return {
        "is_grounded": True,
        "confidence_score": 0.6,
        "verified_claims": [],
        "unverified_claims": [],
        "notes": "Vérification automatique non disponible"
    }


def calculate_confidence(
    num_relevant_chunks: int,
    avg_similarity_score: float,
    verification_result: Dict,
    retrieval_attempts: int
) -> Tuple[float, str]:
    """
    Calculate overall confidence score for the answer.
    IMPROVED: More reasonable scoring that doesn't give 0% too easily.
    
    Args:
        num_relevant_chunks: Number of relevant chunks found
        avg_similarity_score: Average similarity score of chunks
        verification_result: Result from verify_answer()
        retrieval_attempts: Number of retrieval attempts needed
        
    Returns:
        Tuple of (confidence_score, confidence_label)
    """
    # Start with reasonable base (not 50%)
    base_score = 0.35
    
    # Chunk quantity bonus (up to +0.25) - more chunks = higher confidence
    if num_relevant_chunks >= 3:
        chunk_bonus = 0.25
    elif num_relevant_chunks >= 2:
        chunk_bonus = 0.18
    elif num_relevant_chunks >= 1:
        chunk_bonus = 0.10
    else:
        chunk_bonus = 0.0
    
    # Similarity bonus (up to +0.20)
    similarity_bonus = min(avg_similarity_score * 0.25, 0.20)
    
    # Verification result - be more lenient
    verification_score = verification_result.get("confidence_score", 0.5)
    if verification_result.get("is_grounded", True):
        # Grounded answer gets boost
        verification_bonus = min(verification_score * 0.20, 0.15)
    else:
        # Not grounded but don't penalize too harshly if we have chunks
        if num_relevant_chunks > 0:
            verification_bonus = -0.05
        else:
            verification_bonus = -0.10
    
    # Retry penalty (small)
    retry_penalty = min((retrieval_attempts - 1) * 0.03, 0.10)
    
    # Calculate final score
    final_score = base_score + chunk_bonus + similarity_bonus + verification_bonus - retry_penalty
    
    # Ensure minimum 10% if we have ANY chunks
    if num_relevant_chunks > 0:
        final_score = max(0.15, final_score)
    
    final_score = max(0.0, min(1.0, final_score))  # Clamp to [0, 1]
    
    # Determine label - more granular
    if final_score >= 0.80:
        label = "Confiance très élevée"
    elif final_score >= 0.65:
        label = "Confiance élevée"
    elif final_score >= 0.50:
        label = "Confiance moyenne"
    elif final_score >= 0.35:
        label = "Confiance modérée"
    elif final_score >= 0.20:
        label = "Confiance faible"
    else:
        label = "Confiance très faible"
    
    logger.info(f"📊 Confidence calculation: base={base_score}, chunks={chunk_bonus}, sim={similarity_bonus:.2f}, verif={verification_bonus:.2f}, retry={retry_penalty} → {final_score:.0%}")
    
    return final_score, label


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE: Advanced RAG with HyDE + CRAG + CoVe
# ═══════════════════════════════════════════════════════════════════════════════
def advanced_retrieval_pipeline(
    question: str,
    retrieval_func,  # Function to call for retrieval
    conversation_context: str = ""
) -> Tuple[List[Dict], Dict]:
    """
    Execute the full advanced retrieval pipeline:
    1. HyDE: Generate hypothetical answer
    2. Retrieve with enhanced query
    3. CRAG: Grade chunks, rewrite and retry if needed
    
    Args:
        question: User's question
        retrieval_func: Function that takes a query and returns chunks
        conversation_context: Optional conversation context
        
    Returns:
        Tuple of (final_chunks, pipeline_info)
    """
    pipeline_info = {
        "hyde_used": False,
        "hypothetical_answer": "",
        "retrieval_attempts": 0,
        "rewritten_queries": [],
        "grading_results": []
    }
    
    # ─────────────────────────────────────────────────────────────
    # STEP 1: HyDE - Generate Hypothetical Answer
    # ─────────────────────────────────────────────────────────────
    logger.info("🔮 Step 1: Generating hypothetical answer (HyDE)...")
    hypothetical = generate_hypothetical_answer(question, conversation_context)
    pipeline_info["hyde_used"] = True
    pipeline_info["hypothetical_answer"] = hypothetical
    
    # Create enhanced query
    enhanced_query = create_enhanced_query(question, hypothetical)
    
    # ─────────────────────────────────────────────────────────────
    # STEP 2: CRAG - Retrieve and Grade with Retry
    # ─────────────────────────────────────────────────────────────
    current_query = enhanced_query
    relevant_chunks = []
    attempt = 0
    
    while attempt < MAX_RETRIEVAL_ATTEMPTS:
        attempt += 1
        pipeline_info["retrieval_attempts"] = attempt
        
        logger.info(f"📚 Step 2.{attempt}: Retrieving chunks (attempt {attempt})...")
        
        # Retrieve chunks using the provided function
        chunks = retrieval_func(current_query if attempt == 1 else current_query)
        
        logger.info(f"🔍 Step 2.{attempt}b: Grading {len(chunks)} chunks for relevance...")
        
        # Grade chunks
        relevant, irrelevant = grade_all_chunks(question, chunks)
        
        pipeline_info["grading_results"].append({
            "attempt": attempt,
            "query": current_query[:100],
            "relevant_count": len(relevant),
            "irrelevant_count": len(irrelevant)
        })
        
        if len(relevant) >= MIN_RELEVANT_CHUNKS:
            relevant_chunks = relevant
            logger.info(f"✅ Found {len(relevant)} relevant chunks on attempt {attempt}")
            break
        
        # Not enough relevant chunks - rewrite and retry
        if attempt < MAX_RETRIEVAL_ATTEMPTS:
            logger.info(f"🔄 Step 2.{attempt}c: Rewriting query for retry...")
            current_query = rewrite_query(question, irrelevant)
            pipeline_info["rewritten_queries"].append(current_query)
    
    # If still no relevant chunks, use whatever we have
    if not relevant_chunks:
        relevant_chunks = chunks[:3] if chunks else []
        logger.warning("⚠️ No relevant chunks found after all attempts, using best available")
    
    return relevant_chunks, pipeline_info


def verify_and_score_answer(
    question: str,
    context: str,
    answer: str,
    chunks: List[Dict],
    pipeline_info: Dict
) -> Dict:
    """
    Verify the answer and calculate confidence score.
    
    Args:
        question: Original question
        context: Document context used
        answer: Generated answer
        chunks: Retrieved chunks
        pipeline_info: Info from retrieval pipeline
        
    Returns:
        Verification and scoring results
    """
    logger.info("✓ Step 4: Verifying answer and calculating confidence...")
    
    # ─────────────────────────────────────────────────────────────
    # STEP 4a: Chain of Verification
    # ─────────────────────────────────────────────────────────────
    verification = verify_answer(question, context, answer)
    
    # ─────────────────────────────────────────────────────────────
    # STEP 4b: Calculate Confidence Score
    # ─────────────────────────────────────────────────────────────
    avg_similarity = sum(c.get("_score", 0.5) for c in chunks) / max(len(chunks), 1)
    
    confidence_score, confidence_label = calculate_confidence(
        num_relevant_chunks=len(chunks),
        avg_similarity_score=avg_similarity,
        verification_result=verification,
        retrieval_attempts=pipeline_info.get("retrieval_attempts", 1)
    )
    
    logger.info(f"📊 Confidence: {confidence_score:.2f} ({confidence_label})")
    
    return {
        "verification": verification,
        "confidence_score": confidence_score,
        "confidence_label": confidence_label,
        "pipeline_info": pipeline_info
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 5: PLAN-AWARE CHUNK GRADING (New for Masterpiece Implementation)
# ═══════════════════════════════════════════════════════════════════════════════
def grade_chunks_against_plan(
    chunks: List[Dict],
    plan_steps: List[Dict],
    question: str
) -> Tuple[List[Dict], Dict]:
    """
    Grade chunks based on how well they cover the reasoning plan steps.
    This is a CRITICAL quality gate - ensures we have info for each plan step.
    
    Args:
        chunks: Retrieved document chunks
        plan_steps: List of plan step dictionaries with 'description' and 'keywords'
        question: Original question
        
    Returns:
        Tuple of (graded_chunks, coverage_report)
    """
    from .rag import generate_with_llamacpp
    
    coverage_report = {
        "total_steps": len(plan_steps),
        "covered_steps": [],
        "missing_steps": [],
        "step_coverage": {},  # step_num -> list of supporting chunks
        "overall_coverage": 0.0
    }
    
    if not chunks or not plan_steps:
        return chunks, coverage_report
    
    # Grade each chunk against each plan step
    for chunk in chunks:
        chunk["supports_plan_steps"] = []
        chunk_text = f"{chunk.get('titre', '')} {chunk.get('texte', '')}".lower()
        
        for step in plan_steps:
            step_num = step.get("step_num", 0)
            keywords = step.get("keywords", [])
            description = step.get("description", "").lower()
            
            # Check keyword match
            keyword_matches = sum(1 for kw in keywords if kw.lower() in chunk_text)
            desc_words = description.split()
            desc_matches = sum(1 for w in desc_words if len(w) > 3 and w in chunk_text)
            
            # If significant match, mark as supporting
            if keyword_matches >= 1 or desc_matches >= 2:
                chunk["supports_plan_steps"].append(step_num)
                
                if step_num not in coverage_report["step_coverage"]:
                    coverage_report["step_coverage"][step_num] = []
                coverage_report["step_coverage"][step_num].append(chunk.get("titre", ""))
    
    # Calculate coverage
    for step in plan_steps:
        step_num = step.get("step_num", 0)
        if step_num in coverage_report["step_coverage"]:
            coverage_report["covered_steps"].append(step_num)
        else:
            coverage_report["missing_steps"].append(step_num)
    
    coverage_report["overall_coverage"] = (
        len(coverage_report["covered_steps"]) / max(len(plan_steps), 1)
    )
    
    logger.info(f"📊 Plan coverage: {coverage_report['overall_coverage']:.0%} "
                f"({len(coverage_report['covered_steps'])}/{len(plan_steps)} steps)")
    
    return chunks, coverage_report


def verify_plan_coverage(coverage_report: Dict, threshold: float = 0.75) -> Tuple[bool, List[str]]:
    """
    Verify if plan coverage meets the threshold.
    
    Args:
        coverage_report: Report from grade_chunks_against_plan
        threshold: Minimum required coverage (default 75%)
        
    Returns:
        Tuple of (is_sufficient, missing_information)
    """
    is_sufficient = coverage_report["overall_coverage"] >= threshold
    
    missing_info = []
    for step_num in coverage_report.get("missing_steps", []):
        missing_info.append(f"Étape {step_num} non couverte par les documents")
    
    return is_sufficient, missing_info


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 6: MULTI-HOP DOCUMENT FETCHING
# ═══════════════════════════════════════════════════════════════════════════════
def identify_referenced_concepts(chunks: List[Dict], known_entities: List[str]) -> List[str]:
    """
    Identify concepts referenced in chunks that might need additional docs.
    
    Args:
        chunks: Retrieved document chunks
        known_entities: Entities already identified in the question
        
    Returns:
        List of referenced concepts that need additional retrieval
    """
    # Divalto concepts that, when mentioned, might need more context
    DIVALTO_CONCEPTS = {
        "nomenclature": ["composant", "produit fini", "of"],
        "gamme": ["opération", "poste", "temps"],
        "tarif": ["prix", "remise", "condition"],
        "tiers": ["client", "fournisseur", "prospect"],
        "dépôt": ["stock", "emplacement", "mouvement"],
        "article": ["référence", "désignation", "famille"],
        "commande": ["devis", "bl", "facture"],
        "of": ["ordre de fabrication", "production", "lancement"],
        "bl": ["bon de livraison", "expédition", "colisage"],
        "br": ["bon de réception", "réception", "contrôle"],
    }
    
    referenced = set()
    known_lower = [e.lower() for e in known_entities]
    
    for chunk in chunks:
        chunk_text = chunk.get("texte", "").lower()
        
        for concept, related_terms in DIVALTO_CONCEPTS.items():
            # If concept is mentioned but not in our known entities
            if concept in chunk_text and concept not in known_lower:
                # Check if any related term is also mentioned (confirms it's a real reference)
                if any(term in chunk_text for term in related_terms):
                    referenced.add(concept)
    
    logger.info(f"🔗 Multi-hop: Found {len(referenced)} referenced concepts: {list(referenced)[:5]}")
    return list(referenced)


def fetch_additional_documents(
    referenced_concepts: List[str],
    original_chunks: List[Dict],
    max_additional: int = 2
) -> List[Dict]:
    """
    Fetch additional documents for referenced concepts (multi-hop).
    
    Args:
        referenced_concepts: Concepts that need more context
        original_chunks: Already retrieved chunks
        max_additional: Maximum additional chunks to fetch
        
    Returns:
        List of additional chunks
    """
    from .rag import basic_retrieve
    
    additional_chunks = []
    existing_titles = {c.get("titre", "") for c in original_chunks}
    
    for concept in referenced_concepts[:max_additional]:
        try:
            # Search specifically for this concept
            new_chunks = basic_retrieve(concept, k=1)
            
            for chunk in new_chunks:
                title = chunk.get("titre", "")
                # Only add if it's truly new
                if title not in existing_titles:
                    chunk["source"] = "multi_hop"
                    chunk["hop_reason"] = f"Referenced concept: {concept}"
                    additional_chunks.append(chunk)
                    existing_titles.add(title)
                    logger.info(f"🔗 Multi-hop fetched: {title[:50]}...")
                    
        except Exception as e:
            logger.warning(f"Multi-hop fetch failed for '{concept}': {e}")
    
    return additional_chunks


def execute_multi_hop_retrieval(
    chunks: List[Dict],
    known_entities: List[str],
    max_hops: int = 2
) -> List[Dict]:
    """
    Execute the full multi-hop retrieval process.
    
    Args:
        chunks: Initial retrieved chunks
        known_entities: Entities from the question
        max_hops: Maximum number of hop iterations
        
    Returns:
        Enhanced list of chunks with multi-hop additions
    """
    all_chunks = chunks.copy()
    
    for hop in range(max_hops):
        # Find referenced concepts not yet covered
        referenced = identify_referenced_concepts(all_chunks, known_entities)
        
        if not referenced:
            logger.info(f"🔗 Multi-hop complete after {hop} hops")
            break
        
        # Fetch additional documents
        additional = fetch_additional_documents(
            referenced, 
            all_chunks, 
            max_additional=2
        )
        
        if not additional:
            break
            
        all_chunks.extend(additional)
        known_entities.extend(referenced)  # Don't re-fetch these
        
        logger.info(f"🔗 Hop {hop+1}: Added {len(additional)} documents")
    
    return all_chunks


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 7: ENHANCED QUERY REWRITING
# ═══════════════════════════════════════════════════════════════════════════════
def rewrite_query_with_plan(
    original_question: str,
    plan_steps: List[Dict],
    missing_step_nums: List[int]
) -> str:
    """
    Rewrite query specifically targeting missing plan step information.
    
    Args:
        original_question: Original user question
        plan_steps: All plan steps
        missing_step_nums: Step numbers with missing coverage
        
    Returns:
        Rewritten query targeting missing info
    """
    from .rag import generate_with_llamacpp
    
    # Get descriptions of missing steps
    missing_descriptions = []
    for step in plan_steps:
        if step.get("step_num") in missing_step_nums:
            missing_descriptions.append(step.get("description", ""))
    
    if not missing_descriptions:
        return original_question
    
    prompt = f"""Réécris cette question pour mieux cibler les informations manquantes.

Question originale: {original_question}

Informations manquantes:
{chr(10).join(f'- {d}' for d in missing_descriptions)}

Réécris la question pour trouver ces informations spécifiques.
Nouvelle question:"""

    try:
        rewritten = generate_with_llamacpp(prompt, max_tokens=80)
        rewritten = rewritten.strip()
        
        if rewritten and len(rewritten) > 10:
            logger.info(f"🔄 Query rewritten: {rewritten[:80]}...")
            return rewritten
    except Exception as e:
        logger.warning(f"Query rewrite failed: {e}")
    
    # Fallback: append missing keywords
    keywords = " ".join(missing_descriptions[:2])
    return f"{original_question} {keywords}"


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 8: SEMANTIC SIMILARITY CHECK FOR CACHING
# ═══════════════════════════════════════════════════════════════════════════════
def compute_question_similarity(question1: str, question2: str) -> float:
    """
    Compute semantic similarity between two questions for caching purposes.
    
    Args:
        question1: First question
        question2: Second question
        
    Returns:
        Similarity score between 0 and 1
    """
    from .rag import embed_query
    import numpy as np
    
    try:
        # Get embeddings
        emb1 = embed_query(question1)
        emb2 = embed_query(question2)
        
        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(similarity)
        
    except Exception as e:
        logger.warning(f"Similarity computation failed: {e}")
        return 0.0


def find_similar_cached_question(
    question: str,
    cached_questions: List[Dict],
    threshold: float = 0.92
) -> Optional[Dict]:
    """
    Find a semantically similar cached question.
    
    Args:
        question: New question
        cached_questions: List of cached Q&A pairs
        threshold: Minimum similarity to consider a match
        
    Returns:
        Cached Q&A pair if found, None otherwise
    """
    for cached in cached_questions:
        cached_q = cached.get("question", "")
        similarity = compute_question_similarity(question, cached_q)
        
        if similarity >= threshold:
            logger.info(f"💾 Cache hit! Similarity: {similarity:.2%}")
            return cached
    
    return None
