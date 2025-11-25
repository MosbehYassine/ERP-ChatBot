# services/title_generator.py
import logging
from .rag import generate_with_llamacpp, _llama_lock, _init_llama

logger = logging.getLogger(__name__)

def generate_conversation_title(messages):
    """
    Génère un titre pertinent pour une conversation à partir des deux premiers messages.
    """
    if not messages:
        return "Nouvelle conversation"

    # Construire le prompt pour le modèle
    text = "\n".join([
        f"{m['role'].capitalize()} : {m['content']}"
        for m in messages[:2]  # uniquement les deux premiers
    ])

    prompt = f"""
Tu es un assistant intelligent. Ton rôle est de créer un titre court, clair et représentatif d'une conversation.
Le titre doit résumer le sujet principal discuté entre l'utilisateur et l'assistant.

Voici le début de la conversation :
{text}

Donne-moi uniquement un titre concis (moins de 10 mots), sans guillemets ni ponctuation finale.
Titre :
""".strip()

    try:
        title = generate_with_llamacpp(prompt, max_tokens=50)
        # Nettoyage du titre
        title = title.replace("\n", " ").strip(" -–—.,;:!?\"'")
        if len(title) > 120:
            title = title[:117] + "..."
        return title or "Nouvelle conversation"
    except Exception as e:
        logger.exception("Erreur génération titre : %s", e)
        return "Nouvelle conversation"
