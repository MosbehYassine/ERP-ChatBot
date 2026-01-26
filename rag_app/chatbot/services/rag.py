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
MAX_TOKENS = getattr(settings, "RAG_MAX_RESPONSE_TOKENS", 500)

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

# Llama singleton + lock
_llama = None
_llama_lock = threading.Lock()
def _init_llama():
    global _llama
    if _llama is None:
        _llama = Llama(
            model_path=LLAMA_MODEL_PATH,
            n_ctx=4096,
            n_gpu_layers=0, # CPU only
            seed=42,
            f16_kv=True,
            logits_all=False,
            use_mlock=False, # Let OS manage memory
            embedding=False,
            n_threads=6, # 6/8 threads to keep OS responsive
            n_batch=1024, # Larger batch for prompt processing
            verbose=False
        )
    return _llama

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

def get_feedback_boost_scores():
    """
    Returns a dict mapping chunk titles to boost scores based on user feedback.
    Positive feedback = boost (+0.1), Negative feedback = slight penalty (-0.05).
    This enables Human-in-the-Loop learning where good chunks rank higher over time.
    """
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
        
        return boost_scores
    except Exception as e:
        logger.warning(f"Could not get feedback boost scores: {e}")
        return {}


def rag_pipeline(query: str, k: int = DEFAULT_K, conversation_history: list = None):
    """
    RAG pipeline with session management and Human-in-the-Loop learning support.
    
    Args:
        query: The user's current question
        k: Number of chunks to retrieve
        conversation_history: Optional list of previous messages [{"role": "user"|"assistant", "content": "..."}]
    
    Returns:
        tuple: (response_text, retrieved_chunks, timings)
    """
    # Check if FAISS is available
    if not _init_faiss():
        # Fallback response when RAG files are not available
        logger.warning("RAG files not available, returning fallback response")
        response = "Je suis désolé, mais le système RAG n'est pas encore configuré. Les fichiers FAISS et de mapping sont nécessaires pour répondre aux questions sur Divalto. Veuillez configurer les fichiers RAG pour activer cette fonctionnalité."
        return response, [], {"embed_time": 0, "faiss_time": 0, "rerank_time": 0, "gen_time": 0, "total_time": 0}
    
    t0 = time.time()
    q_emb = get_query_embedding(query)
    t1 = time.time()
    distances, indices = index.search(q_emb, k * 2)
    t2 = time.time()

    retrieved_raw = [chunks[int(idx)] for idx in indices[0] if int(idx) < len(chunks)]
    tokenized = [c["texte"].split() for c in retrieved_raw]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.split())

    # Get feedback boost scores for Human-in-the-Loop learning
    feedback_boosts = get_feedback_boost_scores()
    if feedback_boosts:
        logger.info(f"📊 Human-in-the-Loop: {len(feedback_boosts)} chunks have feedback boosts")

    combined = []
    for i, c in enumerate(retrieved_raw):
        sim = 1 - float(distances[0][i]) if distances is not None else 0.0
        bm = float(bm25_scores[i]) if i < len(bm25_scores) else 0.0
        base_score = 0.7 * sim + 0.3 * bm
        
        # Apply feedback boost/penalty from Human-in-the-Loop learning
        titre = c.get("titre", "")
        feedback_boost = feedback_boosts.get(titre, 0)
        final_score = base_score + feedback_boost
        
        # Log when a boost is applied
        if feedback_boost != 0:
            logger.info(f"  ✨ Boost applied: {titre[:40]}... → {feedback_boost:+.2f} (final: {final_score:.3f})")
        
        combined.append((final_score, c))

    combined.sort(key=lambda x: x[0], reverse=True)
    topk = combined[:k]
    retrieved_chunks = [{**c, "_score": float(s)} for s,c in topk]
    t3 = time.time()

    context = "\n".join([c["titre"] + " : " + c["texte"] for _,c in topk])
    
    # Build conversation history section for context memory
    history_text = ""
    if conversation_history and len(conversation_history) > 0:
        # Limit to last 6 messages (3 exchanges) to avoid token overflow
        recent_history = conversation_history[-6:]
        history_lines = []
        for msg in recent_history:
            role_label = "Utilisateur" if msg.get("role") == "user" else "Assistant"
            # Truncate very long messages to save tokens
            content = msg.get("content", "")[:500]
            history_lines.append(f"{role_label}: {content}")
        history_text = "\n".join(history_lines)
    
    start_gen = time.time()
    
    # Use DSPy Chain of Thought for step-by-step reasoning
    reasoning = ""
    try:
        from .cot_module import process_with_cot
        response, reasoning = process_with_cot(
            context=context,
            question=query,
            conversation_history=history_text
        )
        logger.info(f"🧠 Chain of Thought reasoning: {len(reasoning)} chars")
    except Exception as e:
        logger.warning(f"DSPy CoT failed, falling back to direct generation: {e}")
        # Fallback to direct generation if DSPy fails
        history_section = f"""
**Historique de la conversation** (pour contexte):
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
    
    end_gen = time.time()

    timings = {
        "embed_time": t1 - t0,
        "faiss_time": t2 - t1,
        "rerank_time": t3 - t2,
        "gen_time": end_gen - start_gen,
        "total_time": end_gen - t0,
    }
    return response, retrieved_chunks, timings, reasoning
