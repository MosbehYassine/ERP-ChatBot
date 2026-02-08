import os, json, time, threading, logging
from django.conf import settings

import numpy as np
import faiss
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel
from llama_cpp import Llama

logger = logging.getLogger(__name__)

# Config
FAISS_INDEX_PATH = getattr(settings, "RAG_FAISS_INDEX", None)
MAPPING_JSON_PATH = getattr(settings, "RAG_MAPPING_JSON", None)
EMBEDDING_MODEL_NAME = getattr(settings, "RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
LLAMA_MODEL_PATH = getattr(settings, "RAG_LLAMA_MODEL_PATH", None)
DEFAULT_K = getattr(settings, "RAG_DEFAULT_K", 3)
MAX_TOKENS = getattr(settings, "RAG_MAX_RESPONSE_TOKENS", 2500)

# ═══════════════════════════════════════════════════════════════════════════════
# ADVANCED RAG CONFIGURATION (Pro Level: HyDE + CRAG + Verification)
# ═══════════════════════════════════════════════════════════════════════════════
ENABLE_ADVANCED_RAG = True  # Set to False to disable advanced features
ENABLE_HYDE = True          # Hypothetical Document Embeddings
ENABLE_CRAG = True          # Corrective RAG with chunk grading
ENABLE_VERIFICATION = True  # Chain of Verification for hallucination detection
ENABLE_WEB_SEARCH_FALLBACK = True  # Web search when knowledge base insufficient
ENABLE_GLOSSARY_CHECK = True  # Check built-in glossary for common terms

# Embedding model (CPU) - Lazy loading
device = "cpu"
tokenizer = None
embedding_model = None

def _init_embedding_model():
    global tokenizer, embedding_model
    if tokenizer is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
            embedding_model = AutoModel.from_pretrained(EMBEDDING_MODEL_NAME).to(device)
            embedding_model.eval()
            logger.info(f"Loaded embedding model: {EMBEDDING_MODEL_NAME}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

# FAISS and mapping - Lazy loading
index = None
chunks = []

def _init_faiss():
    global index, chunks
    if index is None:
        if not (FAISS_INDEX_PATH and MAPPING_JSON_PATH):
            logger.warning("RAG_FAISS_INDEX and RAG_MAPPING_JSON not configured")
            return False
        
        if not os.path.exists(FAISS_INDEX_PATH):
            logger.warning(f"FAISS index not found at: {FAISS_INDEX_PATH}")
            return False
            
        if not os.path.exists(MAPPING_JSON_PATH):
            logger.warning(f"Mapping JSON not found at: {MAPPING_JSON_PATH}")
            return False
        
        try:
            index = faiss.read_index(FAISS_INDEX_PATH)
            with open(MAPPING_JSON_PATH, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            logger.info(f"Loaded FAISS index with {len(chunks)} chunks")
            return True
        except Exception as e:
            logger.error(f"Failed to load FAISS index: {e}")
            return False
    return True

# Llama model - Lazy loading with proper error handling
_llama = None
_llama_lock = threading.Lock()

def _init_llama():
    """Initialize Llama model with proper error handling for compatibility."""
    global _llama
    if _llama is None:
        try:
            # Verify the path exists first
            if not os.path.exists(LLAMA_MODEL_PATH):
                raise FileNotFoundError(f"Model file not found: {LLAMA_MODEL_PATH}")
            
            logger.info(f"Loading Llama model from: {LLAMA_MODEL_PATH}")
            
            # Suppress the __del__ sampler error by monkey-patching
            import warnings
            warnings.filterwarnings('ignore', message='.*sampler.*')
            
            _llama = Llama(
                model_path=LLAMA_MODEL_PATH,
                n_ctx=4096,
                n_gpu_layers=0,  # CPU only
                seed=42,
                f16_kv=True,
                logits_all=False,
                use_mlock=False,  # Let OS manage memory
                embedding=False,
                n_threads=6,  # 6/8 threads to keep OS responsive
                n_batch=1024,  # Larger batch for prompt processing
                verbose=False  # Suppress warnings
            )
            logger.info("✅ Llama model initialized successfully")
        except Exception as e:
            logger.error(f"❌ Failed to initialize Llama model: {e}")
            logger.error(f"   Model path: {LLAMA_MODEL_PATH}")
            logger.error(f"   Path exists: {os.path.exists(LLAMA_MODEL_PATH)}")
            raise
    return _llama


def _cleanup_llama():
    """Safely cleanup Llama model to avoid attribute errors."""
    global _llama
    if _llama is not None:
        try:
            # The sampler attribute error is a bug in llama-cpp-python
            # It happens during cleanup and is safe to ignore
            import sys
            import io
            
            # Redirect stderr to suppress the attribute error
            old_stderr = sys.stderr
            sys.stderr = io.StringIO()
            
            try:
                if hasattr(_llama, 'close'):
                    _llama.close()
            finally:
                sys.stderr = old_stderr
                
        except (AttributeError, Exception) as e:
            # Sampler attribute error is expected and harmless
            if 'sampler' not in str(e):
                logger.debug(f"Llama cleanup warning: {e}")
        finally:
            _llama = None

def get_query_embedding(query: str):
    _init_embedding_model()  # Ensure model is loaded
    inputs = tokenizer(query, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = embedding_model(**inputs)
    mask = inputs['attention_mask']
    embeddings = (outputs.last_hidden_state * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return embeddings.cpu().numpy()

def generate_with_llamacpp(prompt: str, max_tokens=int(MAX_TOKENS)):
    with _llama_lock:
        llama = _init_llama()
        out = llama(prompt, max_tokens=max_tokens, temperature=0.7, top_p=0.9, stop=["</s>"])
        return out["choices"][0]["text"].strip()

# Simple in-memory cache for feedback scores (TTL 5 minutes)
_feedback_cache = {
    "scores": {},
    "last_updated": 0
}

def get_feedback_boost_scores():
    """
    Returns a dict mapping chunk titles to boost scores based on user feedback.
    Positive feedback = boost (+0.1), Negative feedback = slight penalty (-0.05).
    
    Includes TTL caching (5 min) to avoid DB hits on every request.
    """
    global _feedback_cache
    
    current_time = time.time()
    # Return cached if valid (less than 300 seconds old)
    if current_time - _feedback_cache["last_updated"] < 300 and _feedback_cache["scores"]:
        return _feedback_cache["scores"]
        
    try:
        from chatbot.models import MessageFeedback, RetrievedChunk
        
        boost_scores = {}
        
        # Get all feedback with associated chunks
        feedbacks = MessageFeedback.objects.select_related('message').prefetch_related('message__retrieved_chunks')
        
        for fb in feedbacks:
            for chunk in fb.message.retrieved_chunks.all():
                titre = chunk.titre
                if titre not in boost_scores:
                    boost_scores[titre] = 0
                
                if fb.feedback_type == 'positive':
                    boost_scores[titre] += 0.1  # Boost positive feedback
                else:
                    boost_scores[titre] -= 0.05  # Slight penalty for negative
        
        # Update cache
        _feedback_cache = {
            "scores": boost_scores,
            "last_updated": current_time
        }
        logger.info(f"🔄 Feedback scores cache updated ({len(boost_scores)} items)")
        
        return boost_scores
    except Exception as e:
        logger.warning(f"Could not get feedback boost scores: {e}")
        return _feedback_cache.get("scores", {})


def basic_retrieve(query: str, k: int = DEFAULT_K) -> list:
    """
    Basic retrieval function using FAISS + BM25 hybrid search.
    This is extracted for reuse by the advanced RAG module.
    
    Args:
        query: Search query string
        k: Number of chunks to retrieve
        
    Returns:
        List of chunk dictionaries with scores
    """
    if not _init_faiss():
        return []
    
    # Get query embedding
    q_emb = get_query_embedding(query)
    
    # FAISS search
    distances, indices = index.search(q_emb, k * 2)
    retrieved_raw = [chunks[int(idx)] for idx in indices[0] if int(idx) < len(chunks)]
    
    # BM25 reranking
    tokenized = [c["texte"].split() for c in retrieved_raw]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.split())
    
    # Get feedback boost scores
    feedback_boosts = get_feedback_boost_scores()
    
    # Combine scores
    combined = []
    for i, c in enumerate(retrieved_raw):
        sim = 1 - float(distances[0][i]) if distances is not None else 0.0
        bm = float(bm25_scores[i]) if i < len(bm25_scores) else 0.0
        base_score = 0.7 * sim + 0.3 * bm
        
        # Apply feedback boost
        titre = c.get("titre", "")
        feedback_boost = feedback_boosts.get(titre, 0)
        final_score = base_score + feedback_boost
        
        combined.append((final_score, c))
    
    # Sort and return top k
    combined.sort(key=lambda x: x[0], reverse=True)
    return [{**c, "_score": float(s)} for s, c in combined[:k]]


def rag_pipeline(query: str, k: int = DEFAULT_K, conversation_history: list = None, conversation_summary: str = None):
    """
    Advanced RAG pipeline with Pro Level features:
    - HyDE: Hypothetical Document Embeddings for better retrieval
    - CRAG: Corrective RAG with chunk grading and query rewriting
    - CoVe: Chain of Verification for hallucination detection
    - Session memory with sliding window + progressive summarization
    - Human-in-the-Loop learning from feedback
    
    Args:
        query: The user's current question
        k: Number of chunks to retrieve
        conversation_history: Optional list of recent messages
        conversation_summary: Optional LLM-generated summary of older messages
    
    Returns:
        tuple: (response_text, retrieved_chunks, timings, reasoning)
    """
    # Check if FAISS is available
    if not _init_faiss():
        logger.warning("RAG files not available, returning fallback response")
        response = "Je suis désolé, mais le système RAG n'est pas encore configuré. Les fichiers FAISS et de mapping sont nécessaires pour répondre aux questions sur Divalto. Veuillez configurer les fichiers RAG pour activer cette fonctionnalité."
        return response, [], {"embed_time": 0, "faiss_time": 0, "rerank_time": 0, "gen_time": 0, "total_time": 0, "advanced_rag": {}}, ""
    
    t0 = time.time()
    advanced_rag_info = {}
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 0: CHECK GLOSSARY FOR QUICK ANSWERS (Definitional Questions)
    # ═══════════════════════════════════════════════════════════════════════════
    if ENABLE_GLOSSARY_CHECK:
        logger.info(f"📚 Phase 0: Checking glossary for: '{query}'")
        try:
            from .web_search_service import check_glossary
            glossary_result = check_glossary(query)
            if glossary_result:
                answer, reasoning = glossary_result
                logger.info("📚 ✅ GLOSSARY HIT - returning instant answer!")
                return answer, [], {
                    "embed_time": 0, "faiss_time": 0, "rerank_time": 0, 
                    "gen_time": time.time() - t0, "total_time": time.time() - t0,
                    "advanced_rag": {"source": "glossary", "confidence": 1.0}
                }, reasoning
            else:
                logger.info("📚 No glossary match, proceeding to RAG...")
        except Exception as e:
            logger.warning(f"📚 Glossary check error: {e}")
            import traceback
            logger.warning(traceback.format_exc())
    else:
        logger.info("📚 Glossary check DISABLED")
    
    # Build conversation context for HyDE
    history_context = ""
    if conversation_summary:
        history_context = conversation_summary[:300]
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 1: ADVANCED RETRIEVAL (HyDE + CRAG)
    # ═══════════════════════════════════════════════════════════════════════════
    if ENABLE_ADVANCED_RAG and (ENABLE_HYDE or ENABLE_CRAG):
        try:
            from .advanced_rag import (
                generate_hypothetical_answer,
                create_enhanced_query,
                grade_all_chunks,
                rewrite_query,
                verify_answer,
                calculate_confidence
            )
            
            logger.info("🚀 Using Advanced RAG Pipeline (Pro Level)")
            
            # Store HyDE answer for potential fallback use
            hypothetical = ""
            
            # ─────────────────────────────────────────────────────────────────
            # STEP 1: HyDE - Generate Hypothetical Answer
            # ─────────────────────────────────────────────────────────────────
            if ENABLE_HYDE:
                logger.info("🔮 HyDE: Generating hypothetical answer...")
                hypothetical = generate_hypothetical_answer(query, history_context)
                enhanced_query = create_enhanced_query(query, hypothetical)
                advanced_rag_info["hyde"] = {
                    "hypothetical_answer": hypothetical,  # Store FULL answer for fallback
                    "enabled": True
                }
            else:
                enhanced_query = query
                hypothetical = ""
                advanced_rag_info["hyde"] = {"enabled": False}
            
            t1 = time.time()
            
            # ─────────────────────────────────────────────────────────────────
            # STEP 2: Initial Retrieval with Enhanced Query
            # ─────────────────────────────────────────────────────────────────
            retrieved_chunks = basic_retrieve(enhanced_query, k)
            t2 = time.time()
            
            # ─────────────────────────────────────────────────────────────────
            # STEP 3: CRAG - Grade Chunks and Retry if Needed
            # ─────────────────────────────────────────────────────────────────
            if ENABLE_CRAG:
                logger.info("� CRAG: Grading chunk relevance...")
                relevant_chunks, irrelevant_chunks = grade_all_chunks(query, retrieved_chunks)
                
                advanced_rag_info["crag"] = {
                    "enabled": True,
                    "relevant_count": len(relevant_chunks),
                    "irrelevant_count": len(irrelevant_chunks),
                    "retry_needed": False
                }
                
                # If not enough relevant chunks (less than 2), rewrite and retry
                # This ensures the "intermediare" evaluator triggers the "2 time retrieval" as requested
                if len(relevant_chunks) < 2 and len(irrelevant_chunks) > 0:
                    logger.info("🔄 CRAG: Rewriting query and retrying...")
                    rewritten = rewrite_query(query, irrelevant_chunks)
                    retrieved_chunks = basic_retrieve(rewritten, k)
                    
                    # Grade again
                    relevant_chunks, _ = grade_all_chunks(query, retrieved_chunks)
                    advanced_rag_info["crag"]["retry_needed"] = True
                    advanced_rag_info["crag"]["rewritten_query"] = rewritten[:100]
                    advanced_rag_info["crag"]["relevant_after_retry"] = len(relevant_chunks)
                
                # Use relevant chunks if available, otherwise use all
                if relevant_chunks:
                    retrieved_chunks = relevant_chunks
            else:
                advanced_rag_info["crag"] = {"enabled": False}
            
            t3 = time.time()
            
        except Exception as e:
            logger.warning(f"Advanced RAG failed, falling back to basic: {e}")
            advanced_rag_info["error"] = str(e)
            # Fallback to basic retrieval
            t1 = time.time()
            retrieved_chunks = basic_retrieve(query, k)
            t2 = t3 = time.time()
    else:
        # Basic retrieval (Advanced RAG disabled)
        logger.info("📚 Using Basic RAG Pipeline")
        t1 = time.time()
        retrieved_chunks = basic_retrieve(query, k)
        t2 = t3 = time.time()
        advanced_rag_info["basic_mode"] = True
    
    # Build context from retrieved chunks
    context = "\n".join([
        f"{c.get('titre', '')}: {c.get('texte', '')}" 
        for c in retrieved_chunks
    ])
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 2: BUILD CONVERSATION CONTEXT
    # ═══════════════════════════════════════════════════════════════════════════
    history_text = ""
    
    # Include summary for long-term context
    if conversation_summary:
        history_text = f"**Résumé des échanges précédents**:\n{conversation_summary}\n\n"
        logger.info(f"📚 Including conversation summary: {len(conversation_summary)} chars")
    
    # Include recent messages for immediate context
    if conversation_history and len(conversation_history) > 0:
        recent_history = conversation_history[-10:]
        history_lines = []
        for msg in recent_history:
            role_label = "Utilisateur" if msg.get("role") == "user" else "Assistant"
            content = msg.get("content", "")[:500]
            history_lines.append(f"{role_label}: {content}")
        history_text += "**Échanges récents**:\n" + "\n".join(history_lines)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 3: GENERATE ANSWER WITH CHAIN OF THOUGHT
    # ═══════════════════════════════════════════════════════════════════════════
    start_gen = time.time()
    reasoning = ""
    
    try:
        from .cot_module import process_with_cot
        response, reasoning = process_with_cot(
            question=query,
            conversation_history=history_text,
            context_override=context 
        )
        logger.info(f"🧠 Chain of Thought reasoning: {len(reasoning)} chars")
    except Exception as e:
        logger.warning(f"DSPy CoT failed, falling back to direct generation: {e}")
        history_section = f"""
**Mémoire de la conversation**:
{history_text}

""" if history_text else ""
        
        prompt = f"""Tu es un expert en Divalto. Réponds à la question suivante en te basant EXCLUSIVEMENT sur le contexte fourni. 
Si le contexte ne contient pas l'information exacte, dis : "Le contexte ne contient pas assez d'information pour répondre précisément."
Utilise l'historique de la conversation pour comprendre les références comme "il", "le", "ça", etc.

**Glossaire** :
- PFC : Prévision Facturation Contrat
- C&L : Commerce & Logistique
- BL : Bon de Livraison
{history_section}
**Question actuelle** : {query}

**Contexte documentaire** :
{context}

**Réponse** :"""
        response = generate_with_llamacpp(prompt)
        reasoning = "Mode direct (sans raisonnement étape par étape)"
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 4: CHAIN OF VERIFICATION (CoVe)
    # ═══════════════════════════════════════════════════════════════════════════
    confidence = 0.5  # Default confidence (will be updated by verification)
    confidence_label = "Confiance modérée"
    
    if ENABLE_ADVANCED_RAG and ENABLE_VERIFICATION:
        try:
            from .advanced_rag import verify_answer, calculate_confidence
            
            logger.info("✓ CoVe: Verifying answer grounding...")
            verification = verify_answer(query, context, response)
            
            # Calculate confidence score
            avg_score = sum(c.get("_score", 0.5) for c in retrieved_chunks) / max(len(retrieved_chunks), 1)
            confidence, confidence_label = calculate_confidence(
                num_relevant_chunks=len(retrieved_chunks),
                avg_similarity_score=avg_score,
                verification_result=verification,
                retrieval_attempts=2 if advanced_rag_info.get("crag", {}).get("retry_needed") else 1
            )
            
            advanced_rag_info["verification"] = {
                "enabled": True,
                "is_grounded": verification.get("is_grounded", True),
                "confidence_score": confidence,
                "confidence_label": confidence_label,
                "notes": verification.get("notes", "")
            }
            
            # Add verification info to reasoning
            if not verification.get("is_grounded", True):
                reasoning += f"\n\n⚠️ **Avertissement de vérification**: {verification.get('notes', 'Certaines informations peuvent nécessiter une vérification.')}"
            
            reasoning += f"\n\n📊 **Confiance**: {confidence_label} ({confidence:.0%})"
            
            logger.info(f"📊 Verification complete: {confidence_label} ({confidence:.0%})")
            
        except Exception as e:
            logger.warning(f"Verification failed: {e}")
            advanced_rag_info["verification"] = {"enabled": True, "error": str(e)}
    else:
        advanced_rag_info["verification"] = {"enabled": False}
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 4.5: INTELLIGENT FALLBACK (HyDE first, then Web Search)
    # ═══════════════════════════════════════════════════════════════════════════
    # Get HyDE answer if it was generated
    hyde_answer = advanced_rag_info.get("hyde", {}).get("hypothetical_answer", "")
    
    # Fallback Logic - Only if we really messed up
    if not response or (confidence < 0.2 and len(response) < 50):
        logger.info(f"⚠️ Critical failure (Conf: {confidence:.0%}, Len: {len(response)}), initiating fallback...")
        
        # Priority 1: Use HyDE answer if available
        if hyde_answer and len(hyde_answer) > 100:
            logger.info(f"🔮 Fallback: Using HyDE answer ({len(hyde_answer)} chars)")
            response = hyde_answer
            reasoning += "\n\n⚠️ **Note**: Réponse basée sur la connaissance générale (HyDE) car la recherche documentaire n'a pas abouti."
            advanced_rag_info["fallback"] = {"type": "hyde", "reason": "insufficient_context"}
            
        # Priority 2: Web Search
        elif ENABLE_WEB_SEARCH_FALLBACK:
            try:
                from .web_search_service import web_search_fallback
                logger.info("🌐 Fallback: Triggering Web Search...")
                
                web_result = web_search_fallback(query, confidence, history_text)
                if web_result:
                    web_answer, web_reasoning, web_results = web_result
                    response = web_answer
                    reasoning += f"\n\n🌐 **Note**: {web_reasoning}"
                    advanced_rag_info["fallback"] = {"type": "web_search", "count": len(web_results)}
            except Exception as e:
                logger.error(f"Web fallback failed: {e}")
                
    else:
        advanced_rag_info["fallback"] = {"type": "none", "reason": "sufficient_response"}
    
    end_gen = time.time()
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 5: COMPILE RESULTS
    # ═══════════════════════════════════════════════════════════════════════════
    timings = {
        "embed_time": t1 - t0,
        "faiss_time": t2 - t1,
        "rerank_time": t3 - t2,
        "gen_time": end_gen - start_gen,
        "total_time": end_gen - t0,
        "advanced_rag": advanced_rag_info
    }
    
    return response, retrieved_chunks, timings, reasoning


# ═══════════════════════════════════════════════════════════════════════════════
# MASTERPIECE RAG PIPELINE - Full 10-Step Chain of Thought
# ═══════════════════════════════════════════════════════════════════════════════
ENABLE_MASTERPIECE_COT = True  # Set to True to use the new 10-step pipeline

def masterpiece_rag_pipeline(
    query: str, 
    k: int = DEFAULT_K, 
    conversation_history: list = None, 
    conversation_summary: str = None
):
    """
    MASTERPIECE RAG Pipeline - Production-grade Chain of Thought.
    
    This is the ultimate pipeline that combines:
    - Semantic caching for efficiency
    - Full 10-step Chain of Thought reasoning
    - Plan-based retrieval and verification
    - Multi-hop document fetching
    - Self-critique and iterative refinement
    - Hallucination detection
    - Source citations and confidence calibration
    
    Args:
        query: The user's question
        k: Number of chunks to retrieve
        conversation_history: Recent conversation messages
        conversation_summary: Summary of older conversation
        
    Returns:
        tuple: (response_text, retrieved_chunks, timings, reasoning)
    """
    import time
    t0 = time.time()
    
    # Format conversation context
    history_text = ""
    if conversation_history:
        history_text = "\n".join([
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in conversation_history[-5:]
        ])
    if conversation_summary:
        history_text = f"[Résumé précédent: {conversation_summary[:200]}]\n{history_text}"
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 0: CHECK SEMANTIC CACHE
    # ═══════════════════════════════════════════════════════════════════════════
    try:
        from .semantic_cache_service import get_cache_hit, store_in_cache
        
        cache_result = get_cache_hit(query)
        if cache_result:
            answer, trace = cache_result
            logger.info("💾 Returning cached answer!")
            return (
                answer,
                [],  # No chunks for cached
                {
                    "total_time": time.time() - t0,
                    "source": "semantic_cache",
                    "cached": True
                },
                trace or "Réponse récupérée du cache sémantique."
            )
    except Exception as e:
        logger.warning(f"Cache check failed: {e}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # MAIN: Use Full 10-Step Chain of Thought
    # ═══════════════════════════════════════════════════════════════════════════
    try:
        from .cot_module import process_with_cot
        
        logger.info("🧠 Starting MASTERPIECE Chain of Thought Pipeline...")
        
        # Run the full 10-step pipeline
        result = process_with_cot(query, history_text, return_trace=True)
        
        # Extract results
        response = result.get("answer", "")
        reasoning = result.get("reasoning_trace", "")
        chunks = result.get("chunks", [])
        
        # Build timings
        timings = {
            "total_time": time.time() - t0,
            "cot_steps": result.get("steps_completed", 10),
            "refinement_iterations": result.get("refinements", 0),
            "source": result.get("source", "cot_pipeline"),
            "confidence": result.get("confidence", 0.5),
            "used_glossary": result.get("used_glossary", False),
            "used_web_search": result.get("used_web_search", False),
            "cached": False
        }
        
        # Store in cache if quality is good
        quality = result.get("quality_score", 5.0)
        confidence = result.get("confidence", 0.5)
        
        try:
            store_in_cache(
                question=query,
                answer=response,
                thinking_trace=reasoning,
                quality_score=quality,
                confidence_score=confidence
            )
        except Exception as e:
            logger.warning(f"Failed to cache result: {e}")
        
        logger.info(f"🧠 Masterpiece CoT complete in {timings['total_time']:.2f}s")
        return response, chunks, timings, reasoning
        
    except Exception as e:
        logger.error(f"Masterpiece CoT failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        
        # Fallback to original pipeline
        logger.info("⚠️ Falling back to standard pipeline...")
        return rag_pipeline(query, k, conversation_history, conversation_summary)


def embed_query(query: str):
    """
    Get embedding for a query string.
    Exported for use by caching services.
    """
    _init_embedding_model()
    return get_query_embedding(query).flatten()
