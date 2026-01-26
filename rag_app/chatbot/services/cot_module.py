"""
Chain of Thought Module for Divalto Q&A using DSPy
Uses DSPy's ChainOfThought for step-by-step reasoning in French.

Required by: Chef's specification for "Chain of thoughts: raisonner étape par étape"
"""
import dspy
import logging
import threading

logger = logging.getLogger(__name__)

# Thread-safe initialization
_dspy_lock = threading.Lock()
_dspy_initialized = False
_cot_module = None


def _ensure_dspy_initialized():
    """Initialize DSPy exactly once, thread-safe."""
    global _dspy_initialized, _cot_module
    
    if _dspy_initialized:
        return _cot_module
    
    with _dspy_lock:
        if _dspy_initialized:
            return _cot_module
        
        try:
            from .dspy_adapter import get_dspy_lm
            
            lm = get_dspy_lm(max_tokens=1000)
            dspy.configure(lm=lm)
            
            _cot_module = DivaltoCoTModule()
            _dspy_initialized = True
            
            logger.info("✅ DSPy initialized successfully")
            return _cot_module
            
        except Exception as e:
            logger.error(f"Failed to initialize DSPy: {e}")
            raise


class DivaltoQASignature(dspy.Signature):
    """
    DSPy Signature pour Q&A Divalto avec raisonnement Chain of Thought.
    
    IMPORTANT: Toutes les réponses doivent être EN FRANÇAIS avec un 
    raisonnement détaillé étape par étape.
    """
    # Inputs
    context: str = dspy.InputField(
        desc="Documentation Divalto extraite de la base de connaissances"
    )
    question: str = dspy.InputField(
        desc="Question de l'utilisateur sur Divalto ERP"
    )
    historique: str = dspy.InputField(
        desc="Historique de la conversation précédente",
        default=""
    )
    
    # Outputs - EXPLICIT FRENCH INSTRUCTIONS
    reasoning: str = dspy.OutputField(
        desc="""RAISONNEMENT ÉTAPE PAR ÉTAPE EN FRANÇAIS.
        
Format OBLIGATOIRE:
**Étape 1 - Analyse de la question**: [Qu'est-ce que l'utilisateur demande?]
**Étape 2 - Recherche dans le contexte**: [Quelles informations pertinentes?]
**Étape 3 - Connexion des informations**: [Comment répondre à la question?]
**Étape 4 - Conclusion**: [Synthèse pour la réponse finale]

Tu DOIS suivre ce format avec les 4 étapes numérotées."""
    )
    
    answer: str = dspy.OutputField(
        desc="""RÉPONSE COMPLÈTE ET DÉTAILLÉE EN FRANÇAIS.

La réponse doit être:
- Rédigée en français courant et professionnel
- Claire, structurée et informative
- Basée exclusivement sur le contexte documentaire fourni
- Assez détaillée pour être vraiment utile à l'utilisateur

Si le contexte ne contient pas l'information, dis-le clairement."""
    )


class DivaltoCoTModule(dspy.Module):
    """
    Module DSPy avec Chain of Thought pour Divalto.
    Implémente le raisonnement étape par étape requis par le chef.
    """
    
    def __init__(self):
        super().__init__()
        self.cot = dspy.ChainOfThought(DivaltoQASignature)
    
    def forward(self, context: str, question: str, historique: str = "") -> dspy.Prediction:
        """Traite une question avec raisonnement Chain of Thought."""
        logger.info(f"🔗 DSPy CoT: {question[:50]}...")
        
        # Contexte enrichi avec instructions explicites
        enhanced_context = f"""=== INSTRUCTIONS ===
Tu es un expert Divalto ERP. Tu DOIS répondre EN FRANÇAIS.
Tu DOIS suivre le format de raisonnement en 4 étapes.

=== GLOSSAIRE DIVALTO ===
- BL: Bon de Livraison
- PFC: Prévision Facturation Contrat
- C&L: Commerce & Logistique
- OF: Ordre de Fabrication
- ERP: Progiciel de Gestion Intégré

=== DOCUMENTATION ===
{context}"""
        
        try:
            result = self.cot(
                context=enhanced_context,
                question=question,
                historique=historique if historique else "Aucun historique"
            )
            
            logger.info(f"✅ DSPy CoT complete: reasoning={len(result.reasoning)} chars")
            return result
            
        except Exception as e:
            logger.error(f"DSPy CoT error: {e}")
            return dspy.Prediction(
                reasoning=f"Erreur de raisonnement: {str(e)}",
                answer="Je suis désolé, une erreur s'est produite."
            )


def process_with_cot(context: str, question: str, conversation_history: str = "") -> tuple:
    """
    Traite une question avec Chain of Thought DSPy.
    
    Returns:
        tuple: (answer, reasoning) - les deux en français
    """
    cot_module = _ensure_dspy_initialized()
    
    result = cot_module(
        context=context,
        question=question,
        historique=conversation_history
    )
    
    return result.answer, result.reasoning
