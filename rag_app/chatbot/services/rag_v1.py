import os, json, time, threading, logging
from django.conf import settings

import numpy as np
import faiss
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel
from llama_cpp import Llama

logger = logging.getLogger(__name__)

# ==============================
# ⚙️ CONFIGURATION GLOBALE
# ==============================
FAISS_INDEX_PATH = getattr(settings, "RAG_FAISS_INDEX", None)
MAPPING_JSON_PATH = getattr(settings, "RAG_MAPPING_JSON", None)
EMBEDDING_MODEL_NAME = getattr(settings, "RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
LLAMA_MODEL_PATH = getattr(settings, "RAG_LLAMA_MODEL_PATH", None)
DEFAULT_K = getattr(settings, "RAG_DEFAULT_K", 3)
MAX_TOKENS = getattr(settings, "RAG_MAX_RESPONSE_TOKENS", 500)

# ==============================
# 🔹 EMBEDDING MODEL
# ==============================
device = "cpu"
tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
embedding_model = AutoModel.from_pretrained(EMBEDDING_MODEL_NAME).to(device)
embedding_model.eval()

# ==============================
# 🔹 CHARGEMENT FAISS ET JSON
# ==============================
if not (FAISS_INDEX_PATH and MAPPING_JSON_PATH):
    raise RuntimeError("Configure RAG_FAISS_INDEX and RAG_MAPPING_JSON in settings.py")

index = faiss.read_index(FAISS_INDEX_PATH)
with open(MAPPING_JSON_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# ==============================
# 🔹 INITIALISATION LLaMA
# ==============================
_llama = None
_llama_lock = threading.Lock()

def _init_llama():
    global _llama
    if _llama is None:
        _llama = Llama(
            model_path=LLAMA_MODEL_PATH,
            n_ctx=4096,
            n_gpu_layers=40,
            seed=42,
            f16_kv=True,
            logits_all=False,
            use_mlock=True,
            embedding=False,
            n_threads=8,
            verbose=False
        )
    return _llama

# ==============================
# 🔹 EMBEDDING UTILITAIRE
# ==============================
def get_query_embedding(query: str):
    inputs = tokenizer(query, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = embedding_model(**inputs)
    mask = inputs['attention_mask']
    embeddings = (outputs.last_hidden_state * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return embeddings.cpu().numpy()

# ==============================
# 🔹 LLAMA GENERATION
# ==============================
def generate_with_llamacpp(prompt: str, max_tokens=int(MAX_TOKENS)):
    with _llama_lock:
        llama = _init_llama()
        out = llama(prompt, max_tokens=max_tokens, temperature=0.7, top_p=0.9, stop=["</s>"])
        return out["choices"][0]["text"].strip()

# ==============================
# 🧠 PIPELINE RAG + RAISONNEMENT
# ==============================
def rag_pipeline(query: str, k: int = DEFAULT_K):
    t0 = time.time()
    logger.info(f"🚀 Lancement du pipeline RAG pour : {query}")

    # === 1️⃣ EMBEDDING ===
    q_emb = get_query_embedding(query)
    t1 = time.time()

    # === 2️⃣ RECHERCHE SEMANTIQUE ===
    distances, indices = index.search(q_emb, k * 2)
    retrieved_raw = [chunks[int(idx)] for idx in indices[0] if int(idx) < len(chunks)]
    t2 = time.time()

    # === 3️⃣ RE-RANKING BM25 ===
    tokenized = [c["texte"].split() for c in retrieved_raw]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.split())

    combined = []
    for i, c in enumerate(retrieved_raw):
        sim = 1 - float(distances[0][i]) if distances is not None else 0.0
        bm = float(bm25_scores[i]) if i < len(bm25_scores) else 0.0
        score = 0.7 * sim + 0.3 * bm
        combined.append((score, c))

    combined.sort(key=lambda x: x[0], reverse=True)
    topk = combined[:k]
    retrieved_chunks = [{**c, "_score": float(s)} for s, c in topk]
    context = "\n".join([f"{c['titre']} : {c['texte']}" for _, c in topk])
    t3 = time.time()

    # ============================
    # 🧩 ETAPE 1 — RAISONNEMENT INITIAL
    # ============================
    reasoning_prompt = f"""
Tu es un expert en Divalto.
Analyse la question suivante et décompose-la en plusieurs étapes logiques en francais  pour bien comprendre ce que cherche l'utilisateur.

**Question :** {query}

Réponds au format suivant :
1. Raisonnement initial (explication)
2. Sous-questions possibles
"""
    reasoning = generate_with_llamacpp(reasoning_prompt, max_tokens=300)
    logger.info(f"🧠 Raisonnement initial :\n{reasoning}")

    # ============================
    # 🧩 ETAPE 2 — SYNTHESE CONTEXTUELLE
    # ============================
    synth_prompt = f"""
Tu disposes maintenant du raisonnement suivant :
{reasoning}

Et du contexte suivant, extrait de la documentation Divalto :
{context}

Sur cette base, reformule un raisonnement final en francais clair et logique avant de donner la réponse finale.
"""
    revised_reasoning = generate_with_llamacpp(synth_prompt, max_tokens=400)
    logger.info(f"🔍 Raisonnement révisé :\n{revised_reasoning}")

    # ============================
    # 🧩 ETAPE 3 — REPONSE FINALE
    # ============================
    answer_prompt = f"""
Voici la question d'origine : {query}

Voici le raisonnement révisé : 
{revised_reasoning}

Contexte documentaire :
{context}

Fournis maintenant la **réponse finale en francais  concise et précise** à la question.
Si l'information n'existe pas dans le contexte, réponds :
"Le contexte ne contient pas assez d'information pour répondre précisément."
"""
    answer = generate_with_llamacpp(answer_prompt, max_tokens=MAX_TOKENS)
    logger.info(f"✅ Réponse finale générée :\n{answer}")

    t4 = time.time()

    timings = {
        "embed_time": t1 - t0,
        "faiss_time": t2 - t1,
        "rerank_time": t3 - t2,
        "generation_time": t4 - t3,
        "total_time": t4 - t0,
    }

    return {
        "question": query,
        "reasoning": reasoning,
        "revised_reasoning": revised_reasoning,
        "answer": answer,
        "context": context,
        "chunks": retrieved_chunks,
        "timings": timings,
    }
