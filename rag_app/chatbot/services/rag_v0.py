import os
import json
import time
import threading
import logging
import re

from django.conf import settings

import numpy as np
import faiss
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel
from llama_cpp import Llama
import dspy

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ======================
# CONFIGURATION
# ======================
FAISS_INDEX_PATH = getattr(settings, "RAG_FAISS_INDEX", None)
MAPPING_JSON_PATH = getattr(settings, "RAG_MAPPING_JSON", None)
EMBEDDING_MODEL_NAME = getattr(settings, "RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
LLAMA_MODEL_PATH = getattr(settings, "RAG_LLAMA_MODEL_PATH", None)
DEFAULT_K = getattr(settings, "RAG_DEFAULT_K", 3)
MAX_TOKENS = getattr(settings, "RAG_MAX_RESPONSE_TOKENS", 500)

# ======================
# DEVICE & EMBEDDING MODEL (auto GPU si dispo)
# ======================
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Device embeddings: {device}")

tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
embedding_model = AutoModel.from_pretrained(EMBEDDING_MODEL_NAME).to(device)
embedding_model.eval()

def get_query_embedding(query: str):
    inputs = tokenizer(query, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = embedding_model(**inputs)
    mask = inputs["attention_mask"]
    embeddings = (outputs.last_hidden_state * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return embeddings.cpu().numpy()[0]  # renvoie 1D vector

# ======================
# INDEX & CHUNKS
# ======================
if FAISS_INDEX_PATH and os.path.exists(FAISS_INDEX_PATH):
    index = faiss.read_index(FAISS_INDEX_PATH)
    logger.info(f"FAISS index chargé depuis {FAISS_INDEX_PATH}")
else:
    logger.error(f"FAISS_INDEX_PATH introuvable ou non défini : {FAISS_INDEX_PATH}")
    index = None

if MAPPING_JSON_PATH and os.path.exists(MAPPING_JSON_PATH):
    with open(MAPPING_JSON_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    logger.info(f"Mapping JSON chargé ({len(chunks)} chunks) depuis {MAPPING_JSON_PATH}")
else:
    logger.error(f"MAPPING_JSON_PATH introuvable ou non défini : {MAPPING_JSON_PATH}")
    chunks = []

# ======================
# LLAMA BACKEND (llama_cpp wrapper)
# ======================
_llama = None
_llama_lock = threading.Lock()

def _init_llama():
    global _llama
    if _llama is None:
        if not LLAMA_MODEL_PATH or not os.path.exists(LLAMA_MODEL_PATH):
            logger.error(f"LLAMA_MODEL_PATH introuvable ou non défini : {LLAMA_MODEL_PATH}")
            raise FileNotFoundError(f"Modèle LLaMA introuvable à l’emplacement : {LLAMA_MODEL_PATH}")

        logger.info("⚡ Initialisation du modèle LLaMA...")
        _llama = Llama(
            model_path=LLAMA_MODEL_PATH,
            n_ctx=4096,
            n_gpu_layers=40,
            seed=42,
            f16_kv=True,
            use_mlock=True,
            n_threads=8,
            verbose=False,
        )
        logger.info("✅ Modèle LLaMA initialisé.")
    return _llama


class LlamaCPPBackend(dspy.LM):
    """
    Backend Llama pour DSPy.
    IMPORTANT: on retourne ici le texte brut produit par le modèle.
    DSPy s'occupe ensuite de parser / adapter ce texte selon la signature.
    """
    def __init__(self, **kwargs):
        self.llama_model = _init_llama()
        super().__init__(model="llama-cpp-custom", **kwargs)
        self.kwargs = kwargs
        logger.info("LlamaCPPBackend initialisé.")

    def __call__(self, messages=None, prompt=None, **kwargs):
        # Construire le prompt à partir de 'messages' (si fournis par DSPy)
        if messages is not None:
            prompt = ""
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    prompt += f"Système : {content}\n"
                elif role == "user":
                    prompt += f"Utilisateur : {content}\n"
                elif role == "assistant":
                    prompt += f"Assistant : {content}\n"
        elif prompt is None:
            raise ValueError("Un 'prompt' ou des 'messages' doivent être fournis")

        logger.info(f"\n=== PROMPT envoyé au modèle LLaMA ===\n{prompt}\n=== FIN DU PROMPT ===")

        merged_kwargs = {**self.kwargs, **kwargs}
        max_tokens = merged_kwargs.get("max_tokens", MAX_TOKENS)
        temperature = merged_kwargs.get("temperature", 0.7)
        top_p = merged_kwargs.get("top_p", 0.9)
        stop = merged_kwargs.get("stop", None)  # si tu veux des stop tokens, config les ici

        # appeler le modèle (thread-safe)
        with _llama_lock:
            result = self.llama_model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop
            )

        # La sortie brute (texte) — on renvoie ce texte tel quel à DSPy
        text = result["choices"][0]["text"].strip()
        logger.info(f"💬 Sortie brute LLaMA :\n{text}")

        # Retour : texte brut (DSPy fera l'adaptation vers les champs)
        return text


# ======================
# SIGNATURES DSPy (en français)
# ======================
class InitialReasoning(dspy.Signature):
    """Décompose la question en plusieurs étapes logiques, en français."""
    question = dspy.InputField(desc="Question posée en français par l'utilisateur.")
    thoughts = dspy.OutputField(desc="Liste d'idées ou sous-questions exprimées en français.")
    reasoning = dspy.OutputField(desc="Explication détaillée en français du raisonnement initial.")

class RetrieveStepContext(dspy.Signature):
    step = dspy.InputField(desc="Étape de raisonnement en français.")
    context = dspy.OutputField(desc="Contexte trouvé en français à partir de la base documentaire.")

class ReviseReasoning(dspy.Signature):
    question = dspy.InputField(desc="Question d'origine en français.")
    reasoning = dspy.InputField(desc="Raisonnement initial rédigé en français.")
    retrieved_context = dspy.InputField(desc="Contexte additionnel en français.")
    revised_reasoning = dspy.OutputField(desc="Raisonnement révisé et enrichi en français.")

class FinalAnswer(dspy.Signature):
    question = dspy.InputField(desc="Question en français.")
    reasoning = dspy.InputField(desc="Raisonnement complet en français.")
    context = dspy.InputField(desc="Contexte en français.")
    answer = dspy.OutputField(desc="Réponse finale concise, claire et entièrement en français.")


# ======================
# MODULE DSPy
# ======================
class DivaltoRATModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.initial_thinker = dspy.ChainOfThought(InitialReasoning)
        self.reviser = dspy.ChainOfThought(ReviseReasoning)
        self.answerer = dspy.ChainOfThought(FinalAnswer)

    def retrieve_context_for_step(self, step_text: str, k=DEFAULT_K):
        """
        Retourne (context_text, retrieved_list).
        retrieved_list = liste de dicts {titre, texte, file, _score, ...} pour pouvoir enregistrer ensuite.
        """
        if index is None or not chunks:
            logger.warning("⚠️ Recherche ignorée : index FAISS ou chunks manquants.")
            return "Aucun contexte disponible.", []

        logger.info(f"🔍 Recherche de contexte pour : {step_text}")
        try:
            q_emb = get_query_embedding(step_text)  # 1D vector
            distances, indices = index.search(np.array([q_emb]).astype('float32'), k)
            
            retrieved = []
            for rank_pos, idx in enumerate(indices[0]):
                if idx == -1:
                    continue
                i = int(idx)
                if 0 <= i < len(chunks):
                    c = chunks[i].copy()
                    # on ajoute un score simple basé sur la distance (si disponible)
                    score = float(distances[0][rank_pos]) if distances is not None else None
                    c["_score"] = score
                    retrieved.append(c)

            if not retrieved:
                return "Aucun contexte pertinent trouvé.", []

            # BM25 ranking local sur les retrieved pour affiner l'ordre
            bm25 = BM25Okapi([c.get("texte", "").split() for c in retrieved])
            scores = bm25.get_scores(step_text.split())
            ranked_pairs = sorted(zip(scores, retrieved), key=lambda x: x[0], reverse=True)
            context_texts = [c["texte"] for _, c in ranked_pairs[:k]]
            retrieved_sorted = [c for _, c in ranked_pairs[:k]]

            logger.info(f"📄 Chunks récupérés : {[t[:100]+'...' for t in context_texts]}")
            return "\n".join(context_texts), retrieved_sorted
        except Exception as e:
            logger.error(f"Erreur lors de la récupération du contexte : {e}")
            return f"Erreur récupération contexte : {e}", []

    def forward(self, question: str):
        """
        Retourne:
            final_answer (str),
            thoughts (list),
            revised_reasoning (str),
            combined_context (str),
            retrieved_chunks (list of dict)
        """
        logger.info(f"🧠 Raisonnement initial pour : {question}")
        initial = self.initial_thinker(question=question)
        
        thoughts = initial.thoughts
        if isinstance(thoughts, str):
            thoughts = [t.strip() for t in thoughts.split("\n") if t.strip()]
        elif not isinstance(thoughts, list):
            thoughts = [str(thoughts)]

        logger.info(f"💡 Étapes de raisonnement : {thoughts}")

        all_contexts = []
        all_retrieved_chunks = []

        for step in thoughts:
            context_text, retrieved_list = self.retrieve_context_for_step(step)
            all_retrieved_chunks.extend(retrieved_list)
            all_contexts.append(f"🔹 [{step}] → {context_text}")

        combined_context = "\n\n".join(all_contexts)
        logger.info(f"📚 Contexte combiné : {combined_context[:500]}...")

        revised = self.reviser(
            question=question,
            reasoning=initial.reasoning,
            retrieved_context=combined_context
        )
        logger.info(f"✏️ Raisonnement révisé : {revised.revised_reasoning}")

        final = self.answerer(
            question=question,
            reasoning=revised.revised_reasoning,
            context=combined_context
        )
        logger.info(f"✅ Réponse finale : {final.answer}")

        return final.answer, thoughts, revised.revised_reasoning, combined_context, all_retrieved_chunks


# ======================
# CONFIGURATION DSPy
# ======================
dspy.configure(
    lm=LlamaCPPBackend(
        temperature=0.7,
        max_tokens=MAX_TOKENS,
        system_prompt=(
            "Tu es un assistant spécialisé dans la documentation Divalto ERP. "
            "Tu raisonnes toujours en français, étape par étape, avec clarté et précision. "
            "Toutes les explications, sous-étapes et réponses doivent être rédigées uniquement en français, "
            "dans un style professionnel et cohérent."
        )
    )
)

rat_model = DivaltoRATModule()

# ======================
# PIPELINE DJANGO (adapté à views.py)
# ======================
def rag_pipeline(question: str):
    """
    Retourne exactement: (response_text, retrieved_chunks, timings)
    - response_text: string (texte final pour l'assistant)
    - retrieved_chunks: list[dict] (éléments récupérés pour enregistrement)
    - timings: dict avec métriques (total_time, etc.)
    """
    logger.info(f"🚀 Lancement du pipeline RAG pour : {question}")
    t0 = time.time()
    try:
        answer, initial_thoughts, revised_reasoning, context, retrieved_chunks = rat_model(question)
    except Exception as e:
        logger.error(f"Erreur durant l’exécution du pipeline RAG : {e}", exc_info=True)
        timings = {"total_time": 0.0}
        # message d'erreur user-friendly
        return "Désolé, une erreur interne est survenue.", [], timings

    t1 = time.time()
    total_time = round(t1 - t0, 3)
    timings = {"total_time": total_time}

    logger.info(f"⏱ Temps total : {total_time}s")

    # answer est supposé être la réponse texte finale
    response_text = answer if isinstance(answer, str) else str(answer)

    return response_text, retrieved_chunks, timings
