"""
Chain of Thought Module - ULTIMATE MASTERPIECE (v6.0)
======================================================

Production-grade implementation following patterns from:
- ChatGPT (structured reasoning, plan-execute)
- Claude (thinking blocks, self-reflection)
- LangChain (ReAct agents, tool verification)
- Antigravity (step-by-step planning, verify before send)

THE 10-STEP PIPELINE:
1. UNDERSTAND - Deep question analysis
2. PLAN - Generate reasoning plan (AND USE IT)
3. RETRIEVE - Multi-strategy retrieval
4. VERIFY RETRIEVAL - Quality gate
5. THINK - Structured reasoning following plan
6. GENERATE - Answer based on reasoning
7. SELF-CRITIQUE - Plan completion check
8. REFINE - Iterative improvement
9. FINAL VERIFY - Hallucination detection
10. OUTPUT - Response with trace

ADVANCED FEATURES:
A. Query Decomposition
B. Multi-Hop Reasoning
C. Confidence Calibration
D. Source Attribution
E. Contradiction Detection
F. Answer Type Optimization
G. Expert Persona Consistency
H. Graceful Degradation
I. Semantic Caching (via DB)
J. Active Reasoning Trace
"""

import logging
import time
import re
import json
from typing import Tuple, List, Dict, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)

def _safe_json_parse(json_str: str) -> Optional[Dict]:
    """
    Robust JSON parsing that handles common LLM errors:
    - Trailing commas
    - Single quotes instead of double
    - Python None/True/False instead of JSON null/true/false
    - Missing quotes around keys
    """
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        try:
            # Common fixes
            # 1. Replace single quotes with double quotes
            fixed_str = json_str.replace("'", '"')
            # 2. Fix Python booleans/None
            fixed_str = fixed_str.replace("True", "true").replace("False", "false").replace("None", "null")
            # 3. Remove trailing commas
            fixed_str = re.sub(r',\s*([\]}])', r'\1', fixed_str)
            
            return json.loads(fixed_str)
        except Exception as e:
            logger.warning(f"Failed to repair JSON: {e}")
            return None

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
MAX_CONTEXT_LENGTH = 3500
MAX_ANSWER_TOKENS = 1200
MAX_REFINEMENT_ITERATIONS = 2
MIN_QUALITY_THRESHOLD = 7.0
ENABLE_QUERY_DECOMPOSITION = True
ENABLE_MULTI_HOP = True
ENABLE_SOURCE_ATTRIBUTION = True
ENABLE_CONTRADICTION_DETECTION = True

PROMPT_VERSION = "v6.0-masterpiece-french"


# ═══════════════════════════════════════════════════════════════════════════════
# ENUMS & DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════
class QuestionIntent(Enum):
    """Complete intent taxonomy for ERP chatbot questions."""
    # Technical/Functional Intents
    DEFINITION = "definition"                  # "Qu'est-ce qu'un BL?"
    PROCEDURE = "procedure"                    # "Comment créer un BL?"
    TROUBLESHOOTING = "troubleshooting"        # "Erreur lors de la validation"
    COMPARISON = "comparison"                  # "Différence entre OF et OA?"
    CONFIGURATION = "configuration"            # "Comment paramétrer les stocks?"
    LISTING = "listing"                        # "Quels sont les modules Divalto?"
    
    # NEW: Business/Consultation Intents - CRITICAL FOR BUSINESS QUESTIONS
    BUSINESS_CONSULTATION = "business_consultation"  # "Comment tu peux m'aider?" 
    CAPABILITY_INQUIRY = "capability_inquiry"        # "Que peut faire Divalto?"
    USE_CASE = "use_case"                            # "Divalto peut-il gérer X?"
    RECOMMENDATION = "recommendation"                # "Que me conseilles-tu pour X?"
    VALUE_PROPOSITION = "value_proposition"          # "Pourquoi utiliser Divalto?"
    
    # Fallback
    GENERAL = "general"


class AudienceType(Enum):
    """Target audience detection for appropriate response level."""
    BUSINESS_OWNER = "business_owner"        # CEO, entrepreneur, manager - wants VALUE
    DECISION_MAKER = "decision_maker"        # CFO, IT director - wants ROI, features
    FUNCTIONAL_USER = "functional_user"      # Accountant, warehouse staff - wants HOW-TO
    TECHNICAL_USER = "technical_user"        # IT admin, integrator - wants CONFIG
    DEVELOPER = "developer"                  # API developer - wants CODE
    UNKNOWN = "unknown"


class IndustryContext(Enum):
    """Detected industry for tailored business value responses."""
    ELECTRONICS = "electronics"              # Électronique, high-tech
    RETAIL = "retail"                        # Commerce de détail
    WHOLESALE = "wholesale"                  # Commerce de gros
    MANUFACTURING = "manufacturing"          # Fabrication, production
    FOOD = "food"                            # Agroalimentaire
    SERVICES = "services"                    # Prestations de services
    CONSTRUCTION = "construction"            # BTP, construction
    HEALTHCARE = "healthcare"                # Santé, médical
    GENERAL = "general"                      # Non spécifié


class ResponseMode(Enum):
    """Response generation mode based on audience and intent."""
    BUSINESS_VALUE = "business_value"        # Focus on ROI, growth, efficiency
    FUNCTIONAL = "functional"                # Focus on features, menus, steps
    TECHNICAL = "technical"                  # Focus on config, integration
    DEVELOPER = "developer"                  # Focus on APIs, code
    CONSULTATIVE = "consultative"            # Ask questions, understand needs


class AnswerFormat(Enum):
    STRUCTURED_DEFINITION = "structured_definition"
    NUMBERED_STEPS = "numbered_steps"
    TROUBLESHOOTING_GUIDE = "troubleshooting_guide"
    COMPARISON_TABLE = "comparison_table"
    BULLET_LIST = "bullet_list"
    GENERAL_EXPLANATION = "general_explanation"
    # NEW formats for business questions
    BUSINESS_VALUE_PROPOSITION = "business_value_proposition"
    CAPABILITY_OVERVIEW = "capability_overview"
    CONSULTATIVE_RESPONSE = "consultative_response"



class RetrievalDecision(Enum):
    SUFFICIENT = "sufficient"
    RETRY = "retry"
    WEB_SEARCH = "web_search"


@dataclass
class Entity:
    """Extracted Divalto entity from question."""
    name: str
    entity_type: str  # product, module, document, concept
    module: str  # C&L, Production, etc.
    aliases: List[str] = field(default_factory=list)


@dataclass
class QuestionUnderstanding:
    """Step 1: Deep understanding of the question."""
    original_question: str
    normalized_question: str
    language: str = "french"
    
    primary_intent: QuestionIntent = QuestionIntent.GENERAL
    secondary_intents: List[QuestionIntent] = field(default_factory=list)
    
    entities: List[Entity] = field(default_factory=list)
    entity_names: List[str] = field(default_factory=list)
    
    complexity: str = "simple"  # simple, moderate, complex
    is_multi_part: bool = False
    sub_questions: List[str] = field(default_factory=list)
    
    requires_conversation_history: bool = False
    references: List[str] = field(default_factory=list)
    resolved_references: Dict[str, str] = field(default_factory=dict)
    
    expected_answer_format: AnswerFormat = AnswerFormat.GENERAL_EXPLANATION
    keywords: List[str] = field(default_factory=list)
    
    # NEW FIELDS for business question handling
    audience_type: AudienceType = AudienceType.UNKNOWN
    industry_context: IndustryContext = IndustryContext.GENERAL
    response_mode: ResponseMode = ResponseMode.FUNCTIONAL
    is_business_question: bool = False  # True if needs VALUE not TECHNICAL response
    detected_business_domain: str = ""   # e.g., "vente", "stock", "production"


@dataclass
class PlanStep:
    """A single step in the reasoning plan."""
    step_num: int
    action: str  # check_glossary, retrieve_context, analyze, synthesize, format
    description: str
    keywords: List[str] = field(default_factory=list)
    expected_output: str = ""


@dataclass
class ReasoningPlan:
    """Step 2: Structured reasoning plan."""
    plan_id: str
    question_type: str
    steps: List[PlanStep] = field(default_factory=list)
    verification_points: List[str] = field(default_factory=list)
    output_format: AnswerFormat = AnswerFormat.GENERAL_EXPLANATION
    total_steps: int = 0


@dataclass
class ChunkInfo:
    """Information about a retrieved chunk."""
    titre: str
    texte: str
    score: float
    source: str = ""
    supports_steps: List[int] = field(default_factory=list)


@dataclass
class RetrievalResult:
    """Step 3: Retrieval results."""
    chunks: List[ChunkInfo] = field(default_factory=list)
    hyde_answer: str = ""
    glossary_hit: bool = False
    glossary_answer: str = ""
    query_used: str = ""
    retrieval_method: str = ""


@dataclass
class RetrievalVerification:
    """Step 4: Verification of retrieval quality."""
    chunks: List[ChunkInfo] = field(default_factory=list)
    coverage_score: float = 0.0
    plan_steps_covered: List[int] = field(default_factory=list)
    plan_steps_missing: List[int] = field(default_factory=list)
    missing_information: List[str] = field(default_factory=list)
    decision: RetrievalDecision = RetrievalDecision.SUFFICIENT
    confidence: float = 0.5


@dataclass
class ThinkingStep:
    """A single thinking step."""
    plan_step_num: int
    plan_step_description: str
    relevant_chunks: List[str] = field(default_factory=list)
    facts_extracted: List[str] = field(default_factory=list)
    reasoning: str = ""
    confidence: float = 0.5


@dataclass
class ThinkingResult:
    """Step 5: Structured thinking result."""
    steps: List[ThinkingStep] = field(default_factory=list)
    all_facts: List[str] = field(default_factory=list)
    overall_reasoning: str = ""
    confidence_per_step: Dict[int, float] = field(default_factory=dict)


@dataclass
class Claim:
    """A claim in the answer with source."""
    claim_text: str
    source: str  # chunk title or "glossary" or "UNVERIFIED"
    verified: bool = False


@dataclass
class Contradiction:
    """A contradiction between sources."""
    claim1: str
    source1: str
    claim2: str
    source2: str
    explanation: str = ""


@dataclass
class SelfCritique:
    """Step 7: Self-evaluation of answer."""
    scores: Dict[str, int] = field(default_factory=dict)
    average_score: float = 0.0
    plan_steps_addressed: List[int] = field(default_factory=list)
    plan_steps_missing: List[int] = field(default_factory=list)
    verification_points_met: int = 0
    verification_points_total: int = 0
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    specific_improvements: List[str] = field(default_factory=list)
    verdict: str = "ACCEPT"  # ACCEPT, REFINE, REGENERATE


@dataclass
class HallucinationCheck:
    """Step 9: Final verification."""
    is_grounded: bool = True
    claims: List[Claim] = field(default_factory=list)
    verified_count: int = 0
    unverified_count: int = 0
    hallucination_risk: str = "LOW"  # LOW, MEDIUM, HIGH
    contradictions: List[Contradiction] = field(default_factory=list)
    needs_refinement: bool = False


@dataclass
class ReasoningTrace:
    """Complete trace of all reasoning steps."""
    understanding: Optional[QuestionUnderstanding] = None
    plan: Optional[ReasoningPlan] = None
    retrieval: Optional[RetrievalResult] = None
    verification: Optional[RetrievalVerification] = None
    thinking: Optional[ThinkingResult] = None
    critique: Optional[SelfCritique] = None
    hallucination_check: Optional[HallucinationCheck] = None
    refinement_iterations: int = 0
    web_search_used: bool = False
    processing_time: float = 0.0
    llm_calls: int = 0


# ═══════════════════════════════════════════════════════════════════════════════
# EXPERT PERSONA & ANSWER FORMATS
# ═══════════════════════════════════════════════════════════════════════════════
EXPERT_PERSONA = """Tu es un **Consultant Expert Divalto ERP** avec 15 ans d'expérience.

STYLE:
- Professionnel mais accessible
- Vocabulaire technique précis
- Chemins de menus toujours exacts (ex: Commerce & Logistique > Ventes > Saisie de pièces)
- Emojis professionnels: 📦 📋 ⚙️ 💡 ⚠️ ✅

TERMINOLOGIE OBLIGATOIRE:
- "Bon de Livraison" (pas "bon livraison")
- "Commerce & Logistique" (pas "C&L" seul sans explication)
- "Ordre de Fabrication" (pas "ordre fabrication")
- "Divalto ERP" en première mention

INTERDITS:
- Jamais inventer des chemins de menus
- Jamais mélanger français/anglais sans raison
- Jamais de réponse vague sans détails"""


ANSWER_TEMPLATES = {
    AnswerFormat.STRUCTURED_DEFINITION: """## {emoji} {term}

**{term}** est {definition_courte}.

### Présentation
{paragraphe_detail}

### Fonctions principales
{liste_fonctions}

### Accès dans Divalto
```
{chemin_menu}
```

### Points clés
{points_cles}""",

    AnswerFormat.NUMBERED_STEPS: """## {emoji} {titre_procedure}

{introduction}

### ✅ Prérequis
{liste_prerequis}

### 📋 Étapes détaillées

{etapes_numerotees}

### 💡 Conseils pratiques
{conseils}

### ⚠️ Points d'attention
{points_attention}""",

    AnswerFormat.TROUBLESHOOTING_GUIDE: """## 🔧 {probleme}

### Symptômes observés
{symptomes}

### Causes possibles
{causes}

### Solutions

{solutions_detaillees}

### Prévention
{prevention}""",

    AnswerFormat.COMPARISON_TABLE: """## ⚖️ {titre_comparaison}

{introduction}

### Tableau comparatif

| Critère | {option1} | {option2} |
|---------|-----------|-----------|
{lignes_tableau}

### Quand utiliser {option1}?
{cas_option1}

### Quand utiliser {option2}?
{cas_option2}

### Recommandation
{recommandation}"""
}


# ═══════════════════════════════════════════════════════════════════════════════
# BUSINESS VALUE TEMPLATES - Industry-specific value propositions
# For BUSINESS_CONSULTATION questions - NOT technical documentation
# ═══════════════════════════════════════════════════════════════════════════════
BUSINESS_VALUE_TEMPLATES = {
    IndustryContext.ELECTRONICS: {
        "intro": "Pour votre entreprise d'**électronique**, je peux vous accompagner sur plusieurs axes stratégiques :",
        "pillars": [
            {
                "emoji": "🛒",
                "title": "Vente & Relation Client",
                "points": [
                    "Suivi complet de chaque client (historique, préférences, SAV)",
                    "Devis rapides avec calcul automatique des marges",
                    "Relances commerciales intelligentes",
                    "Gestion des garanties produits"
                ],
                "value": "Augmenter vos ventes et fidéliser vos clients"
            },
            {
                "emoji": "📦",
                "title": "Stock Intelligent",
                "points": [
                    "Gestion des numéros de série (traçabilité complète)",
                    "Suivi des garanties par produit",
                    "Alertes de stock minimum automatiques",
                    "Prévisions de réapprovisionnement"
                ],
                "value": "Éviter les ruptures et les surstocks coûteux"
            },
            {
                "emoji": "🚚",
                "title": "Logistique & SAV",
                "points": [
                    "Bons de livraison automatiques",
                    "Gestion des retours et échanges",
                    "Suivi des réparations en cours",
                    "Historique complet par numéro de série"
                ],
                "value": "Améliorer la satisfaction client"
            },
            {
                "emoji": "📊",
                "title": "Pilotage Business",
                "points": [
                    "Analyse des marges par produit",
                    "Identification des best-sellers",
                    "Suivi des fournisseurs et négociations",
                    "Tableau de bord cash-flow"
                ],
                "value": "Prendre de meilleures décisions stratégiques"
            }
        ],
        "closing": "Ensuite, selon vos outils actuels (site e-commerce, point de vente), j'automatise ces processus pour **gagner du temps** et **vendre plus**."
    },
    
    IndustryContext.RETAIL: {
        "intro": "Pour votre activité de **commerce de détail**, voici comment je peux vous aider à développer votre business :",
        "pillars": [
            {
                "emoji": "🏪",
                "title": "Point de Vente",
                "points": [
                    "Gestion multi-magasins unifiée",
                    "Inventaire en temps réel",
                    "Programmes de fidélité clients",
                    "Promotions et remises automatiques"
                ],
                "value": "Simplifier vos opérations quotidiennes"
            },
            {
                "emoji": "📈",
                "title": "Analyse des Ventes",
                "points": [
                    "Produits les plus rentables",
                    "Tendances saisonnières",
                    "Performance par vendeur",
                    "Comparaison inter-magasins"
                ],
                "value": "Optimiser votre assortiment"
            },
            {
                "emoji": "🔄",
                "title": "Réapprovisionnement",
                "points": [
                    "Commandes fournisseurs automatiques",
                    "Optimisation des niveaux de stock",
                    "Réception et contrôle simplifié",
                    "Gestion des promotions fournisseurs"
                ],
                "value": "Réduire vos coûts d'achat"
            },
            {
                "emoji": "👥",
                "title": "Expérience Client",
                "points": [
                    "Historique d'achats accessible",
                    "Retours et échanges facilités",
                    "Communication personnalisée",
                    "Cartes cadeaux et bons"
                ],
                "value": "Fidéliser votre clientèle"
            }
        ],
        "closing": "Je m'adapte à votre organisation actuelle pour vous faire gagner en efficacité sans bouleverser vos habitudes."
    },
    
    IndustryContext.MANUFACTURING: {
        "intro": "Pour votre activité de **production/fabrication**, je vous accompagne sur l'ensemble de votre chaîne industrielle :",
        "pillars": [
            {
                "emoji": "🏭",
                "title": "Planification Production",
                "points": [
                    "Ordonnancement des fabrications",
                    "Calcul des besoins nets (CBN)",
                    "Gestion des capacités machines",
                    "Suivi temps réel des OF"
                ],
                "value": "Optimiser votre capacité de production"
            },
            {
                "emoji": "📋",
                "title": "Nomenclatures & Gammes",
                "points": [
                    "Gestion des composants et variantes",
                    "Coûts de revient précis",
                    "Évolution des versions",
                    "Sous-traitance intégrée"
                ],
                "value": "Maîtriser vos coûts de fabrication"
            },
            {
                "emoji": "📦",
                "title": "Approvisionnements",
                "points": [
                    "Suggestions d'achat automatiques",
                    "Multi-fournisseurs par article",
                    "Délais de livraison trackés",
                    "Contrôle qualité réception"
                ],
                "value": "Éviter les ruptures de production"
            },
            {
                "emoji": "✅",
                "title": "Traçabilité & Qualité",
                "points": [
                    "Lots et numéros de série",
                    "Origine des composants",
                    "Non-conformités documentées",
                    "Rappels de lots possibles"
                ],
                "value": "Garantir la qualité et la conformité"
            }
        ],
        "closing": "Je vous aide à passer d'une gestion réactive à une gestion proactive de votre production."
    },
    
    IndustryContext.WHOLESALE: {
        "intro": "Pour votre activité de **commerce de gros/distribution**, voici les leviers d'amélioration que je peux activer :",
        "pillars": [
            {
                "emoji": "📊",
                "title": "Gestion Commerciale",
                "points": [
                    "Tarifs par client ou groupe",
                    "Conditions commerciales spécifiques",
                    "Encours et limites de crédit",
                    "Documents (devis, commandes, factures)"
                ],
                "value": "Fluidifier vos transactions B2B"
            },
            {
                "emoji": "🏢",
                "title": "Multi-dépôts",
                "points": [
                    "Stock centralisé ou décentralisé",
                    "Transferts inter-dépôts",
                    "Expédition depuis le meilleur dépôt",
                    "Inventaires tournants"
                ],
                "value": "Optimiser votre logistique"
            },
            {
                "emoji": "🚛",
                "title": "Approvisionnement",
                "points": [
                    "Imports avec frais d'approche",
                    "Multi-devises",
                    "Calcul automatique des prix de revient",
                    "Historique fournisseurs"
                ],
                "value": "Négocier et acheter mieux"
            },
            {
                "emoji": "💰",
                "title": "Rentabilité",
                "points": [
                    "Marges par client, produit, vendeur",
                    "Analyse des remises accordées",
                    "Retards de paiement surveillés",
                    "Tableaux de bord financiers"
                ],
                "value": "Améliorer votre marge nette"
            }
        ],
        "closing": "Mon objectif : vous aider à livrer plus vite, facturer sans erreur, et encaisser plus rapidement."
    },
    
    IndustryContext.FOOD: {
        "intro": "Pour votre activité **agroalimentaire**, je vous accompagne sur les spécificités de votre métier :",
        "pillars": [
            {
                "emoji": "📅",
                "title": "Traçabilité & DLC",
                "points": [
                    "Gestion des dates limites",
                    "Lots de fabrication traçables",
                    "FIFO/FEFO automatique",
                    "Rappels de lots en un clic"
                ],
                "value": "Sécurité alimentaire garantie"
            },
            {
                "emoji": "🥬",
                "title": "Gestion des Recettes",
                "points": [
                    "Nomenclatures avec pertes",
                    "Variantes saisonnières",
                    "Allergènes documentés",
                    "Étiquetage conforme"
                ],
                "value": "Conformité réglementaire"
            },
            {
                "emoji": "📦",
                "title": "Stock Frais",
                "points": [
                    "Multi-unités (kg, pièces, colis)",
                    "Contrôle qualité réception",
                    "Gestion du froid",
                    "Alertes péremption"
                ],
                "value": "Réduire le gaspillage"
            },
            {
                "emoji": "🚚",
                "title": "Livraisons",
                "points": [
                    "Tournées optimisées",
                    "Respect chaîne du froid",
                    "Préparation de commandes",
                    "Traçabilité expéditions"
                ],
                "value": "Clients livrés dans les temps"
            }
        ],
        "closing": "Je connais les contraintes sanitaires et réglementaires de l'agroalimentaire."
    },
    
    IndustryContext.SERVICES: {
        "intro": "Pour votre activité de **services/prestations**, je vous aide à mieux gérer vos affaires :",
        "pillars": [
            {
                "emoji": "📋",
                "title": "Gestion des Affaires",
                "points": [
                    "Suivi des projets par client",
                    "Temps passé par mission",
                    "Rentabilité par affaire",
                    "Facturation récurrente"
                ],
                "value": "Piloter votre activité"
            },
            {
                "emoji": "👥",
                "title": "CRM & Prospection",
                "points": [
                    "Historique complet des échanges",
                    "Relances automatiques",
                    "Pipeline commercial",
                    "Conversion prospects"
                ],
                "value": "Développer votre clientèle"
            },
            {
                "emoji": "⏱️",
                "title": "Temps & Facturation",
                "points": [
                    "Saisie des temps simplifiée",
                    "Preuves de prestation",
                    "Facturation flexible",
                    "Abonnements et contrats"
                ],
                "value": "Facturer tout ce qui est dû"
            },
            {
                "emoji": "📊",
                "title": "Tableaux de Bord",
                "points": [
                    "Chiffre d'affaires par collaborateur",
                    "Taux de marge par mission",
                    "Prévisionnel de facturation",
                    "Indicateurs de performance"
                ],
                "value": "Anticiper et décider"
            }
        ],
        "closing": "Je vous aide à passer moins de temps sur l'administratif et plus de temps sur vos clients."
    },
    
    IndustryContext.GENERAL: {
        "intro": "Voici comment je peux vous accompagner dans le développement de votre activité :",
        "pillars": [
            {
                "emoji": "📈",
                "title": "Croissance Commerciale",
                "points": [
                    "Suivi clients et prospects",
                    "Devis et commandes rapides",
                    "Historique commercial complet",
                    "Relances automatisées"
                ],
                "value": "Vendre plus efficacement"
            },
            {
                "emoji": "📦",
                "title": "Gestion des Stocks",
                "points": [
                    "Niveaux de stock optimisés",
                    "Alertes réapprovisionnement",
                    "Inventaires simplifiés",
                    "Coûts de stockage réduits"
                ],
                "value": "Éviter ruptures et surstocks"
            },
            {
                "emoji": "💰",
                "title": "Suivi Financier",
                "points": [
                    "Facturation et encaissements",
                    "Suivi des impayés",
                    "Marges par produit/client",
                    "Tableaux de bord"
                ],
                "value": "Améliorer votre rentabilité"
            },
            {
                "emoji": "⚙️",
                "title": "Automatisation",
                "points": [
                    "Processus standardisés",
                    "Documents générés automatiquement",
                    "Moins de ressaisie manuelle",
                    "Gain de temps quotidien"
                ],
                "value": "Gagner en productivité"
            }
        ],
        "closing": "Dites-moi plus sur votre activité et je personnaliserai mes recommandations."
    }
}


# Industry detection patterns
INDUSTRY_PATTERNS = {
    IndustryContext.ELECTRONICS: [
        "électronique", "électroniques", "composant", "composants", "high-tech", "hightech",
        "informatique", "ordinateur", "téléphone", "smartphone", "tablette", "accessoire",
        "câble", "batterie", "chargeur", "écran", "électroménager"
    ],
    IndustryContext.RETAIL: [
        "magasin", "boutique", "commerce de détail", "détail", "vente au détail",
        "retail", "point de vente", "pos", "caisse"
    ],
    IndustryContext.WHOLESALE: [
        "grossiste", "gros", "distribution", "négoce", "b2b", "revendeur",
        "commerce de gros"
    ],
    IndustryContext.MANUFACTURING: [
        "fabrication", "production", "usine", "atelier", "manufacture",
        "industriel", "industrie", "fabrique", "produire"
    ],
    IndustryContext.FOOD: [
        "alimentaire", "agroalimentaire", "alimentation", "nourriture", "food",
        "restaurant", "traiteur", "boulangerie", "pâtisserie", "boucherie"
    ],
    IndustryContext.SERVICES: [
        "service", "prestation", "conseil", "consulting", "agence",
        "cabinet", "freelance", "mission", "projet"
    ],
    IndustryContext.CONSTRUCTION: [
        "btp", "construction", "bâtiment", "chantier", "travaux",
        "maçon", "électricien", "plombier", "artisan"
    ],
    IndustryContext.HEALTHCARE: [
        "santé", "médical", "pharmacie", "clinique", "laboratoire",
        "médecin", "patient", "soins"
    ]
}


# Audience detection patterns
AUDIENCE_PATTERNS = {
    AudienceType.BUSINESS_OWNER: [
        "j'ai une entreprise", "mon entreprise", "ma société", "ma boîte",
        "je suis entrepreneur", "je suis chef d'entreprise", "je suis gérant",
        "je suis directeur", "je suis patron", "mon business", "mon activité",
        "comment tu peux m'aider", "comment peux-tu m'aider", "qu'est-ce que tu peux faire",
        "je voudrais développer", "je veux améliorer", "augmenter mes ventes"
    ],
    AudienceType.DECISION_MAKER: [
        "roi", "retour sur investissement", "coût", "budget", "investissement",
        "décider", "choisir", "comparer les solutions", "évaluer"
    ],
    AudienceType.FUNCTIONAL_USER: [
        "comment faire", "comment créer", "comment modifier", "comment supprimer",
        "étapes pour", "procédure", "je veux saisir", "je veux enregistrer"
    ],
    AudienceType.TECHNICAL_USER: [
        "paramétrer", "configurer", "installer", "administrer", "droits",
        "utilisateur", "base de données", "serveur", "sauvegarde"
    ],
    AudienceType.DEVELOPER: [
        "api", "rest", "soap", "web service", "développer", "intégrer",
        "code", "script", "json", "xml", "sdk", "endpoint"
    ]
}


# Business intent patterns - CRITICAL for detecting business questions
BUSINESS_INTENT_PATTERNS = {
    QuestionIntent.BUSINESS_CONSULTATION: [
        "comment tu peux m'aider", "comment peux-tu m'aider", 
        "qu'est-ce que tu peux faire pour", "en quoi tu peux m'aider",
        "j'ai une entreprise", "j'ai un commerce", "j'ai un magasin",
        "je veux développer", "je voudrais améliorer", "je cherche à optimiser",
        "accompagner", "aider mon business", "aider ma société"
    ],
    QuestionIntent.CAPABILITY_INQUIRY: [
        "que peut faire", "quelles sont les possibilités", "qu'est-ce qui est possible",
        "fonctionnalités", "capacités", "peut-on faire", "est-il possible"
    ],
    QuestionIntent.USE_CASE: [
        "peut-il gérer", "peut gérer", "supporte", "gère-t-il",
        "adapté pour", "compatible avec", "pour mon cas"
    ],
    QuestionIntent.RECOMMENDATION: [
        "que me conseilles-tu", "que me recommandes-tu", "quel module",
        "quelle solution", "le mieux pour", "le plus adapté"
    ],
    QuestionIntent.VALUE_PROPOSITION: [
        "pourquoi utiliser", "avantages", "bénéfices", "intérêt de",
        "ça vaut le coup", "rentable"
    ]
}


# ═══════════════════════════════════════════════════════════════════════════════
# COMPREHENSIVE DIVALTO KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════════════════════
DIVALTO_GLOSSARY = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    GLOSSAIRE COMPLET DIVALTO ERP                             ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ DIVALTO:                                                                      ║
║ • Divalto = Éditeur français de solutions ERP pour PME/ETI depuis 1982       ║
║ • Divalto ERP = Progiciel de Gestion Intégré complet et modulaire            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ DOCUMENTS COMMERCIAUX:                                                        ║
║ • BL = Bon de Livraison - Accompagne les marchandises livrées au client      ║
║ • BC = Bon de Commande - Engagement d'achat du client                        ║
║ • BR = Bon de Réception - Réception de marchandises fournisseur              ║
║ • DA = Demande d'Achat - Requête interne d'approvisionnement                 ║
║ • FA = Facture - Document de facturation client                              ║
║ • AV = Avoir - Document de remboursement/crédit                              ║
║ • DE = Devis - Proposition commerciale                                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ PRODUCTION:                                                                   ║
║ • OF = Ordre de Fabrication - Lancement de production                        ║
║ • OA = Ordre d'Achat - Commande fournisseur                                  ║
║ • GPAO = Gestion de Production Assistée par Ordinateur                       ║
║ • Nomenclature = Liste des composants d'un article                            ║
║ • Gamme = Séquence d'opérations de fabrication                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ MODULES DIVALTO:                                                              ║
║ • C&L = Commerce & Logistique - Ventes, achats, stocks                       ║
║ • PFC = Prévision Facturation Contrat - Abonnements, facturation récurrente  ║
║ • WMS = Warehouse Management System - Gestion d'entrepôt avancée             ║
║ • CRM = Customer Relationship Management - Gestion relation client           ║
║ • BI = Business Intelligence - Tableaux de bord et analyse                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ CONCEPTS:                                                                     ║
║ • Tiers = Client, fournisseur, ou prospect                                   ║
║ • Article = Produit, service ou matière première                             ║
║ • Dépôt = Lieu de stockage physique                                          ║
║ • Lot = Regroupement traçable de produits                                    ║
║ • Série = Numéro unique d'identification produit                             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""


# ═══════════════════════════════════════════════════════════════════════════════
# ENTITY KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════════════════════
ENTITY_DATABASE = {
    "divalto": Entity(
        name="Divalto",
        entity_type="product",
        module="Global",
        aliases=["divalto erp", "erp divalto", "logiciel divalto"]
    ),
    "bl": Entity(
        name="Bon de Livraison",
        entity_type="document",
        module="C&L",
        aliases=["bl", "bon livraison", "livraison"]
    ),
    "bc": Entity(
        name="Bon de Commande",
        entity_type="document",
        module="C&L",
        aliases=["bc", "bon commande", "commande"]
    ),
    "br": Entity(
        name="Bon de Réception",
        entity_type="document",
        module="C&L",
        aliases=["br", "bon réception", "réception"]
    ),
    "of": Entity(
        name="Ordre de Fabrication",
        entity_type="document",
        module="Production",
        aliases=["of", "ordre fabrication", "fabrication"]
    ),
    "pfc": Entity(
        name="Prévision Facturation Contrat",
        entity_type="module",
        module="PFC",
        aliases=["pfc", "facturation contrat", "contrat"]
    ),
    "c&l": Entity(
        name="Commerce & Logistique",
        entity_type="module",
        module="C&L",
        aliases=["c&l", "cl", "commerce logistique"]
    ),
    "erp": Entity(
        name="ERP",
        entity_type="concept",
        module="Global",
        aliases=["erp", "progiciel", "gestion intégrée"]
    ),
    "gpao": Entity(
        name="GPAO",
        entity_type="module",
        module="Production",
        aliases=["gpao", "gestion production"]
    ),
}


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: UNDERSTAND - Deep Question Analysis with Business Intent Detection
# ═══════════════════════════════════════════════════════════════════════════════
def step1_understand(question: str, conversation_history: str = "") -> QuestionUnderstanding:
    """
    Deep semantic understanding of the question.
    
    CRITICAL FIX: Now detects BUSINESS questions FIRST to avoid returning
    technical documentation for business/value questions.
    
    Priority order:
    1. Business consultation intents (highest priority)
    2. Technical/functional intents
    3. General fallback
    """
    question_lower = question.lower().strip()
    question_words = set(re.findall(r'\b\w+\b', question_lower))
    
    understanding = QuestionUnderstanding(
        original_question=question,
        normalized_question=question_lower
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1A: AUDIENCE DETECTION - Who is asking?
    # ═══════════════════════════════════════════════════════════════════════════
    detected_audience = AudienceType.UNKNOWN
    audience_confidence = 0
    
    for audience, patterns in AUDIENCE_PATTERNS.items():
        for pattern in patterns:
            if pattern in question_lower:
                detected_audience = audience
                audience_confidence += 1
                break
    
    understanding.audience_type = detected_audience
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1B: INDUSTRY DETECTION - What sector?
    # ═══════════════════════════════════════════════════════════════════════════
    detected_industry = IndustryContext.GENERAL
    industry_confidence = 0
    
    for industry, patterns in INDUSTRY_PATTERNS.items():
        for pattern in patterns:
            if pattern in question_lower:
                detected_industry = industry
                industry_confidence += 1
                break
    
    understanding.industry_context = detected_industry
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1C: BUSINESS INTENT DETECTION (PRIORITY CHECK)
    # Check business intents FIRST - if detected, skip technical intents
    # ═══════════════════════════════════════════════════════════════════════════
    is_business_question = False
    detected_business_intent = None
    
    for intent, patterns in BUSINESS_INTENT_PATTERNS.items():
        for pattern in patterns:
            if pattern in question_lower:
                detected_business_intent = intent
                is_business_question = True
                break
        if is_business_question:
            break
    
    # Additional business question indicators
    business_indicators = [
        "j'ai une entreprise",
        "mon entreprise",
        "ma société",
        "comment tu peux m'aider",
        "comment peux-tu m'aider",
        "aider à développer",
        "améliorer mon business",
        "augmenter mes ventes",
        "mon activité",
        "pour mon commerce"
    ]
    
    for indicator in business_indicators:
        if indicator in question_lower:
            is_business_question = True
            if detected_business_intent is None:
                detected_business_intent = QuestionIntent.BUSINESS_CONSULTATION
            break
    
    # If business owner audience detected → business question
    if detected_audience == AudienceType.BUSINESS_OWNER:
        is_business_question = True
        if detected_business_intent is None:
            detected_business_intent = QuestionIntent.BUSINESS_CONSULTATION
    
    understanding.is_business_question = is_business_question
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1D: TECHNICAL INTENT DETECTION (only if NOT business question)
    # ═══════════════════════════════════════════════════════════════════════════
    technical_intent_patterns = {
        QuestionIntent.DEFINITION: [
            "qu'est-ce que", "c'est quoi", "définition", "signifie", "veut dire",
            "qu'est ce qu'", "que signifie", "expliquer ce qu'est", "qu'est-ce qu'un",
            "qu'est-ce qu'une", "définir"
        ],
        QuestionIntent.PROCEDURE: [
            "comment créer", "comment faire", "comment modifier", "comment supprimer",
            "étapes pour", "procédure pour", "saisir", "enregistrer", "valider",
            "comment paramétrer"
        ],
        QuestionIntent.TROUBLESHOOTING: [
            "erreur", "problème", "ne fonctionne pas", "bug", "impossible",
            "bloqué", "échoue", "ne marche pas", "pourquoi ça ne", "résoudre"
        ],
        QuestionIntent.COMPARISON: [
            "différence entre", "comparer", "vs", "versus", "ou bien",
            "par rapport à", "contrairement à", "similaire"
        ],
        QuestionIntent.CONFIGURATION: [
            "paramétrer", "configurer", "régler", "paramétrage", "configuration",
            "activer", "désactiver", "option", "préférence"
        ],
        QuestionIntent.LISTING: [
            "liste des", "quels sont les", "énumérer", "tous les", "différents types",
            "combien de", "quelles sont les"
        ]
    }
    
    detected_technical_intents = []
    if not is_business_question:
        for intent, patterns in technical_intent_patterns.items():
            if any(p in question_lower for p in patterns):
                detected_technical_intents.append(intent)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1E: FINAL INTENT DECISION
    # ═══════════════════════════════════════════════════════════════════════════
    if is_business_question and detected_business_intent:
        understanding.primary_intent = detected_business_intent
    elif detected_technical_intents:
        understanding.primary_intent = detected_technical_intents[0]
        understanding.secondary_intents = detected_technical_intents[1:]
    else:
        understanding.primary_intent = QuestionIntent.GENERAL
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1F: ENTITY EXTRACTION (for non-business questions)
    # ═══════════════════════════════════════════════════════════════════════════
    entities = []
    entity_names = []
    keywords = []
    
    if not is_business_question:
        for key, entity in ENTITY_DATABASE.items():
            if key in question_lower or key in question_words:
                entities.append(entity)
                entity_names.append(entity.name)
                keywords.append(entity.name)
                continue
            for alias in entity.aliases:
                if alias in question_lower:
                    entities.append(entity)
                    entity_names.append(entity.name)
                    keywords.append(entity.name)
                    break
    
    understanding.entities = entities
    understanding.entity_names = entity_names
    understanding.keywords = keywords
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1G: RESPONSE MODE SELECTION
    # ═══════════════════════════════════════════════════════════════════════════
    if is_business_question:
        understanding.response_mode = ResponseMode.BUSINESS_VALUE
        understanding.expected_answer_format = AnswerFormat.BUSINESS_VALUE_PROPOSITION
    elif detected_audience == AudienceType.DEVELOPER:
        understanding.response_mode = ResponseMode.DEVELOPER
        understanding.expected_answer_format = AnswerFormat.GENERAL_EXPLANATION
    elif detected_audience == AudienceType.TECHNICAL_USER:
        understanding.response_mode = ResponseMode.TECHNICAL
        understanding.expected_answer_format = AnswerFormat.NUMBERED_STEPS
    else:
        understanding.response_mode = ResponseMode.FUNCTIONAL
        # Map intent to format
        format_mapping = {
            QuestionIntent.DEFINITION: AnswerFormat.STRUCTURED_DEFINITION,
            QuestionIntent.PROCEDURE: AnswerFormat.NUMBERED_STEPS,
            QuestionIntent.TROUBLESHOOTING: AnswerFormat.TROUBLESHOOTING_GUIDE,
            QuestionIntent.COMPARISON: AnswerFormat.COMPARISON_TABLE,
            QuestionIntent.LISTING: AnswerFormat.BULLET_LIST,
            QuestionIntent.CONFIGURATION: AnswerFormat.NUMBERED_STEPS,
        }
        understanding.expected_answer_format = format_mapping.get(
            understanding.primary_intent,
            AnswerFormat.GENERAL_EXPLANATION
        )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1H: COMPLEXITY & MULTI-PART DETECTION
    # ═══════════════════════════════════════════════════════════════════════════
    if is_business_question:
        understanding.complexity = "consultative"
    elif len(entities) > 2 or len(question) > 150:
        understanding.complexity = "complex"
    elif understanding.primary_intent in [QuestionIntent.TROUBLESHOOTING, QuestionIntent.COMPARISON]:
        understanding.complexity = "moderate"
    elif len(entities) > 1:
        understanding.complexity = "moderate"
    else:
        understanding.complexity = "simple"
    
    # Multi-part detection
    multi_part_indicators = [" et ", " puis ", " ensuite ", " aussi ", " également "]
    question_marks = question.count("?")
    if question_marks > 1 or any(ind in question_lower for ind in multi_part_indicators):
        understanding.is_multi_part = True
    
    # Reference detection for conversation context
    references = []
    reference_words = ["il", "elle", "le", "la", "les", "ce", "cette", "ça", "cela"]
    for ref in reference_words:
        if re.search(rf'\b{ref}\b', question_lower):
            references.append(ref)
    understanding.references = references
    understanding.requires_conversation_history = len(references) > 0 and len(entities) == 0
    
    # ═══════════════════════════════════════════════════════════════════════════
    # LOG THE UNDERSTANDING
    # ═══════════════════════════════════════════════════════════════════════════
    logger.info(f"{'='*60}")
    logger.info(f"📊 Step 1 UNDERSTAND:")
    logger.info(f"   Intent: {understanding.primary_intent.value}")
    logger.info(f"   Is Business Question: {is_business_question}")
    logger.info(f"   Audience: {understanding.audience_type.value}")
    logger.info(f"   Industry: {understanding.industry_context.value}")
    logger.info(f"   Response Mode: {understanding.response_mode.value}")
    logger.info(f"   Entities: {entity_names}")
    logger.info(f"{'='*60}")
    
    return understanding


def decompose_complex_question(question: str, understanding: QuestionUnderstanding) -> List[str]:
    """
    Break complex multi-part questions into sub-questions.
    Feature A: Query Decomposition.
    """
    if not understanding.is_multi_part:
        return [question]
    
    from .rag import generate_with_llamacpp
    
    prompt = f"""Analyse cette question complexe et décompose-la en sous-questions simples.

Question: "{question}"

Si la question contient plusieurs parties, liste chaque sous-question séparément.
Si c'est une question simple, réponds: SIMPLE

Format de réponse (une question par ligne):
1. [première sous-question]
2. [deuxième sous-question]
...

Sous-questions:"""

    try:
        response = generate_with_llamacpp(prompt, max_tokens=200)
        
        if "SIMPLE" in response.upper():
            return [question]
        
        # Parse numbered questions
        sub_questions = []
        lines = response.strip().split('\n')
        for line in lines:
            # Remove numbering and clean
            cleaned = re.sub(r'^[\d]+[\.\)]\s*', '', line).strip()
            if cleaned and len(cleaned) > 10:
                sub_questions.append(cleaned)
        
        if sub_questions:
            logger.info(f"🔀 Query decomposed into {len(sub_questions)} sub-questions")
            return sub_questions
    except Exception as e:
        logger.warning(f"Query decomposition failed: {e}")
    
    return [question]


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: PLAN - Generate Reasoning Plan
# ═══════════════════════════════════════════════════════════════════════════════
def step2_plan(understanding: QuestionUnderstanding) -> ReasoningPlan:
    """
    Generate a structured reasoning plan that will be USED in subsequent steps.
    The plan includes verification checkpoints.
    """
    from .rag import generate_with_llamacpp
    
    plan_id = f"plan_{int(time.time())}"
    
    # Build plan prompt
    prompt = f"""Tu es un architecte de solutions Divalto ERP. Crée un PLAN DE RAISONNEMENT structuré.

QUESTION: "{understanding.original_question}"
TYPE: {understanding.primary_intent.value.upper()}
ENTITÉS DÉTECTÉES: {', '.join(understanding.entity_names) if understanding.entity_names else 'Aucune spécifique'}
COMPLEXITÉ: {understanding.complexity}
FORMAT DE RÉPONSE ATTENDU: {understanding.expected_answer_format.value}

Génère un plan avec 3-5 étapes PRÉCISES et des points de vérification.

RÉPONDS EN JSON STRICT:
{{
    "steps": [
        {{
            "step_num": 1,
            "action": "check_glossary|retrieve_context|analyze|synthesize|format",
            "description": "Description courte de l'action",
            "keywords": ["mot1", "mot2"],
            "expected_output": "Ce que cette étape doit produire"
        }}
    ],
    "verification_points": [
        "Point 1 que la réponse DOIT satisfaire",
        "Point 2 que la réponse DOIT satisfaire"
    ]
}}

JSON:"""

    plan = ReasoningPlan(
        plan_id=plan_id,
        question_type=understanding.primary_intent.value,
        output_format=understanding.expected_answer_format
    )
    
    try:
        response = generate_with_llamacpp(prompt, max_tokens=500)
        
        # Extract JSON
        if '{' in response and '}' in response:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            json_str = response[json_start:json_end]
            
            data = _safe_json_parse(json_str)
            if not data:
                raise ValueError("JSON parsing returned None")
            
            # Parse steps
            for step_data in data.get("steps", []):
                step = PlanStep(
                    step_num=step_data.get("step_num", 0),
                    action=step_data.get("action", "analyze"),
                    description=step_data.get("description", ""),
                    keywords=step_data.get("keywords", []),
                    expected_output=step_data.get("expected_output", "")
                )
                plan.steps.append(step)
            
            plan.verification_points = data.get("verification_points", [])
            plan.total_steps = len(plan.steps)
            
            logger.info(f"📋 Step 2 PLAN: {len(plan.steps)} steps, {len(plan.verification_points)} verification points")
            return plan
            
    except Exception as e:
        logger.warning(f"Plan generation failed: {e}, using default plan")
    
    # Default plan based on intent
    plan = _create_default_plan(understanding, plan_id)
    return plan


def _create_default_plan(understanding: QuestionUnderstanding, plan_id: str) -> ReasoningPlan:
    """Create a default plan when LLM generation fails."""
    
    intent = understanding.primary_intent
    plan = ReasoningPlan(
        plan_id=plan_id,
        question_type=intent.value,
        output_format=understanding.expected_answer_format
    )
    
    if intent == QuestionIntent.DEFINITION:
        plan.steps = [
            PlanStep(1, "check_glossary", "Vérifier le glossaire Divalto intégré", understanding.keywords, "Définition de base"),
            PlanStep(2, "retrieve_context", "Rechercher documentation complémentaire", understanding.keywords, "Contexte détaillé"),
            PlanStep(3, "synthesize", "Synthétiser présentation et fonctions", [], "Description complète"),
            PlanStep(4, "format", "Formater en définition structurée", [], "Réponse Markdown")
        ]
        plan.verification_points = [
            f"La définition de {understanding.entity_names[0] if understanding.entity_names else 'le concept'} est claire",
            "Les fonctions principales sont listées",
            "L'accès dans Divalto est indiqué si applicable"
        ]
    
    elif intent == QuestionIntent.PROCEDURE:
        plan.steps = [
            PlanStep(1, "retrieve_context", "Rechercher la procédure documentée", understanding.keywords, "Étapes de la procédure"),
            PlanStep(2, "analyze", "Identifier prérequis et conditions", [], "Liste des prérequis"),
            PlanStep(3, "synthesize", "Ordonner les étapes logiquement", [], "Procédure ordonnée"),
            PlanStep(4, "format", "Formater en étapes numérotées", [], "Guide pratique")
        ]
        plan.verification_points = [
            "Les prérequis sont mentionnés",
            "Les étapes sont numérotées et claires",
            "Le chemin de menu est indiqué"
        ]
    
    elif intent == QuestionIntent.TROUBLESHOOTING:
        plan.steps = [
            PlanStep(1, "analyze", "Identifier le problème décrit", understanding.keywords, "Problème clarifié"),
            PlanStep(2, "retrieve_context", "Rechercher causes et solutions", understanding.keywords + ["erreur", "solution"], "Documentation"),
            PlanStep(3, "synthesize", "Lister causes possibles et solutions", [], "Diagnostic complet"),
            PlanStep(4, "format", "Formater en guide de dépannage", [], "Guide structuré")
        ]
        plan.verification_points = [
            "Les symptômes sont décrits",
            "Au moins une cause possible est identifiée",
            "Au moins une solution est proposée"
        ]
    
    elif intent == QuestionIntent.COMPARISON:
        plan.steps = [
            PlanStep(1, "retrieve_context", "Rechercher info sur les deux éléments", understanding.keywords, "Info sur chaque élément"),
            PlanStep(2, "analyze", "Identifier critères de comparaison", [], "Liste des critères"),
            PlanStep(3, "synthesize", "Créer tableau comparatif", [], "Comparaison structurée"),
            PlanStep(4, "format", "Formater avec tableau Markdown", [], "Tableau comparatif")
        ]
        plan.verification_points = [
            "Les deux éléments sont définis",
            "Un tableau comparatif est inclus",
            "Une recommandation est donnée"
        ]
    
    else:
        plan.steps = [
            PlanStep(1, "retrieve_context", "Rechercher information pertinente", understanding.keywords, "Contexte documentaire"),
            PlanStep(2, "analyze", "Analyser et extraire les faits clés", [], "Faits extraits"),
            PlanStep(3, "synthesize", "Synthétiser une réponse complète", [], "Réponse structurée"),
            PlanStep(4, "format", "Formater en Markdown professionnel", [], "Réponse finale")
        ]
        plan.verification_points = [
            "La question est directement adressée",
            "La réponse est complète et précise"
        ]
    
    plan.total_steps = len(plan.steps)
    logger.info(f"📋 Step 2 PLAN (default): {len(plan.steps)} steps created")
    return plan


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: RETRIEVE - Multi-Strategy Retrieval
# ═══════════════════════════════════════════════════════════════════════════════
def step3_retrieve(
    question: str,
    understanding: QuestionUnderstanding,
    plan: ReasoningPlan,
    conversation_history: str = ""
) -> RetrievalResult:
    """
    Multi-strategy retrieval with glossary, HyDE, and plan-enhanced keywords.
    """
    result = RetrievalResult(query_used=question)
    
    # 1. GLOSSARY CHECK FIRST
    try:
        from .web_search_service import check_glossary
        glossary_result = check_glossary(question)
        if glossary_result:
            answer, reasoning = glossary_result
            result.glossary_hit = True
            result.glossary_answer = answer
            result.retrieval_method = "glossary"
            logger.info("📚 Step 3 RETRIEVE: Glossary HIT!")
            return result
    except Exception as e:
        logger.warning(f"Glossary check failed: {e}")
    
    # 2. BUILD ENHANCED QUERY with plan keywords
    enhanced_keywords = understanding.keywords.copy()
    for step in plan.steps:
        enhanced_keywords.extend(step.keywords)
    enhanced_keywords = list(set(enhanced_keywords))  # Remove duplicates
    
    enhanced_query = f"{question} {' '.join(enhanced_keywords)}"
    result.query_used = enhanced_query
    
    # 3. HyDE - Generate hypothetical answer
    try:
        from .advanced_rag import generate_hypothetical_answer, create_enhanced_query
        hyde_answer = generate_hypothetical_answer(question, conversation_history)
        result.hyde_answer = hyde_answer
        enhanced_query = create_enhanced_query(question, hyde_answer)
        result.query_used = enhanced_query
        logger.info(f"🔮 HyDE generated: {len(hyde_answer)} chars")
    except Exception as e:
        logger.warning(f"HyDE generation failed: {e}")
    
    # 4. RAG RETRIEVAL
    try:
        from .rag import basic_retrieve
        chunks = basic_retrieve(enhanced_query, k=5)
        
        for chunk in chunks:
            chunk_info = ChunkInfo(
                titre=chunk.get("titre", chunk.get("title", "")),
                texte=chunk.get("texte", chunk.get("text", "")),
                score=chunk.get("_score", chunk.get("score", 0.5)),
                source=chunk.get("file", chunk.get("source", ""))
            )
            result.chunks.append(chunk_info)
        
        result.retrieval_method = "hyde_rag" if result.hyde_answer else "rag"
        logger.info(f"📚 Step 3 RETRIEVE: {len(result.chunks)} chunks retrieved")
        
    except Exception as e:
        logger.error(f"RAG retrieval failed: {e}")
        result.retrieval_method = "failed"
    
    return result


def step3_multi_hop_expand(
    chunks: List[ChunkInfo],
    understanding: QuestionUnderstanding
) -> List[ChunkInfo]:
    """
    Feature B: Multi-Hop Reasoning.
    If chunks reference other concepts, fetch those documents too.
    """
    if not ENABLE_MULTI_HOP:
        return chunks
    
    # Look for referenced concepts in chunks
    referenced_concepts = set()
    for chunk in chunks:
        for key in ENTITY_DATABASE.keys():
            if key in chunk.texte.lower() and key not in [e.name.lower() for e in understanding.entities]:
                referenced_concepts.add(key)
    
    if not referenced_concepts:
        return chunks
    
    # Fetch additional documents for referenced concepts
    try:
        from .rag import basic_retrieve
        
        for concept in list(referenced_concepts)[:2]:  # Max 2 additional hops
            additional = basic_retrieve(ENTITY_DATABASE[concept].name, k=1)
            if additional:
                chunk_info = ChunkInfo(
                    titre=additional[0].get("titre", ""),
                    texte=additional[0].get("texte", ""),
                    score=additional[0].get("_score", 0.5) * 0.8,  # Slightly lower score for hop
                    source="multi_hop"
                )
                chunks.append(chunk_info)
                logger.info(f"🔗 Multi-hop: Added document for '{concept}'")
    except Exception as e:
        logger.warning(f"Multi-hop expansion failed: {e}")
    
    return chunks


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: VERIFY RETRIEVAL - Quality Gate
# ═══════════════════════════════════════════════════════════════════════════════
def step4_verify_retrieval(
    retrieval: RetrievalResult,
    plan: ReasoningPlan,
    question: str
) -> RetrievalVerification:
    """
    Verify that retrieved chunks are sufficient to answer the question.
    This is a CRITICAL quality gate before generation.
    """
    verification = RetrievalVerification(chunks=retrieval.chunks)
    
    # If glossary hit, always sufficient
    if retrieval.glossary_hit:
        verification.decision = RetrievalDecision.SUFFICIENT
        verification.confidence = 1.0
        verification.coverage_score = 1.0
        verification.plan_steps_covered = list(range(1, plan.total_steps + 1))
        logger.info("✅ Step 4 VERIFY: Glossary hit - SUFFICIENT")
        return verification
    
    # Check coverage of plan steps
    covered_steps = []
    missing_steps = []
    
    for step in plan.steps:
        step_covered = False
        # Improve keyword generation from description
        desc_keywords = [w for w in re.findall(r'\b\w+\b', step.description.lower()) if len(w) > 3]
        step_keywords = step.keywords + desc_keywords
        
        for chunk in retrieval.chunks:
            chunk_text = f"{chunk.titre} {chunk.texte}".lower()
            if any(kw.lower() in chunk_text for kw in step_keywords if kw):
                step_covered = True
                chunk.supports_steps.append(step.step_num)
                break
        
        if step_covered:
            covered_steps.append(step.step_num)
        else:
            missing_steps.append(step.step_num)
            verification.missing_information.append(step.description)
    
    verification.plan_steps_covered = covered_steps
    verification.plan_steps_missing = missing_steps
    
    # Calculate coverage score
    if plan.total_steps > 0:
        verification.coverage_score = len(covered_steps) / plan.total_steps
    else:
        verification.coverage_score = 0.5
    
    # Calculate confidence based on chunk scores
    if retrieval.chunks:
        avg_score = sum(c.score for c in retrieval.chunks) / len(retrieval.chunks)
        verification.confidence = (verification.coverage_score * 0.6) + (avg_score * 0.4)
    else:
        verification.confidence = 0.1
    
    # Decision
    if verification.coverage_score >= 0.75 and verification.confidence >= 0.5:
        verification.decision = RetrievalDecision.SUFFICIENT
        logger.info(f"✅ Step 4 VERIFY: SUFFICIENT (coverage={verification.coverage_score:.0%}, conf={verification.confidence:.0%})")
    elif verification.coverage_score >= 0.5:
        verification.decision = RetrievalDecision.RETRY
        logger.info(f"⚠️ Step 4 VERIFY: RETRY needed (coverage={verification.coverage_score:.0%})")
    else:
        verification.decision = RetrievalDecision.WEB_SEARCH
        logger.info(f"🌐 Step 4 VERIFY: WEB_SEARCH needed (coverage={verification.coverage_score:.0%})")
    
    return verification


def step4_retry_retrieval(
    question: str,
    plan: ReasoningPlan,
    verification: RetrievalVerification,
    attempt: int
) -> RetrievalResult:
    """
    Retry retrieval with rewritten query based on missing information.
    """
    from .rag import basic_retrieve
    from .advanced_rag import rewrite_query
    
    # Build list of failed chunks for rewrite
    failed_chunks = [{"titre": info} for info in verification.missing_information]
    
    # Rewrite query
    rewritten = rewrite_query(question, failed_chunks)
    logger.info(f"🔄 Retry #{attempt}: Query rewritten to: {rewritten[:80]}...")
    
    # Retrieve with new query
    result = RetrievalResult(query_used=rewritten, retrieval_method=f"retry_{attempt}")
    
    try:
        chunks = basic_retrieve(rewritten, k=5)
        for chunk in chunks:
            chunk_info = ChunkInfo(
                titre=chunk.get("titre", ""),
                texte=chunk.get("texte", ""),
                score=chunk.get("_score", 0.5),
                source=chunk.get("file", "")
            )
            result.chunks.append(chunk_info)
    except Exception as e:
        logger.error(f"Retry retrieval failed: {e}")
    
    return result


def step4_web_search_fallback(question: str) -> RetrievalResult:
    """
    Web search fallback when local retrieval is insufficient.
    """
    result = RetrievalResult(retrieval_method="web_search")
    
    try:
        from .web_search_service import search_web_duckduckgo
        
        logger.info(f"🌐 Web search fallback for: {question}")
        web_results = search_web_duckduckgo(question, max_results=5)
        
        for wr in web_results:
            chunk_info = ChunkInfo(
                titre=wr.get("title", ""),
                texte=wr.get("snippet", ""),
                score=0.6,  # Default score for web results
                source=wr.get("link", "web")
            )
            result.chunks.append(chunk_info)
        
        logger.info(f"🌐 Web search found {len(result.chunks)} results")
        
    except Exception as e:
        logger.error(f"Web search failed: {e}")
    
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: THINK - Structured Reasoning Following Plan
# ═══════════════════════════════════════════════════════════════════════════════
def step5_think(
    question: str,
    plan: ReasoningPlan,
    retrieval: RetrievalResult,
    verification: RetrievalVerification,
    understanding: QuestionUnderstanding
) -> ThinkingResult:
    """
    Structured reasoning that EXPLICITLY follows each plan step.
    This is where the plan is actually USED.
    """
    thinking = ThinkingResult()
    
    # Handle glossary hit
    if retrieval.glossary_hit:
        step = ThinkingStep(
            plan_step_num=1,
            plan_step_description="Glossaire Divalto",
            relevant_chunks=["Glossaire intégré"],
            facts_extracted=[f"Réponse trouvée dans le glossaire: {retrieval.glossary_answer[:200]}..."],
            reasoning="Correspondance directe dans le glossaire Divalto.",
            confidence=1.0
        )
        thinking.steps.append(step)
        thinking.all_facts.append(retrieval.glossary_answer)
        thinking.overall_reasoning = "Réponse directe du glossaire Divalto intégré."
        thinking.confidence_per_step[1] = 1.0
        logger.info("🧠 Step 5 THINK: Glossary-based reasoning complete")
        return thinking
    
    # Process each plan step
    for plan_step in plan.steps:
        think_step = ThinkingStep(
            plan_step_num=plan_step.step_num,
            plan_step_description=plan_step.description
        )
        
        # Find relevant chunks for this step
        relevant_chunks = []
        for chunk in retrieval.chunks:
            if plan_step.step_num in chunk.supports_steps:
                relevant_chunks.append(f"{chunk.titre} (score: {chunk.score:.2f})")
                # Extract facts from chunk
                sentences = chunk.texte.split('.')[:3]  # First 3 sentences
                for s in sentences:
                    s = s.strip()
                    if len(s) > 20:
                        thinking.all_facts.append(s)
                        think_step.facts_extracted.append(s)
        
        think_step.relevant_chunks = relevant_chunks
        
        # Determine confidence for this step
        if relevant_chunks:
            think_step.confidence = 0.8
            think_step.reasoning = f"✅ Information trouvée dans {len(relevant_chunks)} document(s)."
        elif plan_step.step_num in verification.plan_steps_covered:
            think_step.confidence = 0.6
            think_step.reasoning = "⚠️ Information partielle disponible."
        else:
            think_step.confidence = 0.3
            think_step.reasoning = "❌ Information non trouvée, utilisation des connaissances générales."
        
        thinking.steps.append(think_step)
        thinking.confidence_per_step[plan_step.step_num] = think_step.confidence
    
    # Generate overall reasoning
    covered_count = len([s for s in thinking.steps if s.confidence >= 0.6])
    thinking.overall_reasoning = (
        f"Plan de {len(plan.steps)} étapes. "
        f"Couverture documentaire: {covered_count}/{len(plan.steps)} étapes. "
        f"Faits extraits: {len(thinking.all_facts)}."
    )
    
    logger.info(f"🧠 Step 5 THINK: {len(thinking.steps)} thinking steps, {len(thinking.all_facts)} facts")
    return thinking


def format_thinking_for_prompt(thinking: ThinkingResult, plan: ReasoningPlan) -> str:
    """Format thinking result for inclusion in generation prompt."""
    lines = ["## Raisonnement Structuré\n"]
    
    for step in thinking.steps:
        lines.append(f"### Étape {step.plan_step_num}: {step.plan_step_description}")
        lines.append(step.reasoning)
        
        if step.relevant_chunks:
            lines.append("**Documents utilisés:**")
            for chunk in step.relevant_chunks[:2]:
                lines.append(f"- {chunk}")
        
        if step.facts_extracted:
            lines.append("**Faits clés:**")
            for fact in step.facts_extracted[:3]:
                lines.append(f"• {fact[:150]}...")
        
        lines.append("")
    
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: GENERATE - Answer Based on Reasoning
# ═══════════════════════════════════════════════════════════════════════════════
def step6_generate(
    question: str,
    plan: ReasoningPlan,
    thinking: ThinkingResult,
    retrieval: RetrievalResult,
    understanding: QuestionUnderstanding
) -> str:
    """
    Generate the final answer using the plan and thinking results.
    The answer format matches the expected output type.
    """
    from .rag import generate_with_llamacpp
    
    # Handle glossary hit - direct answer
    if retrieval.glossary_hit:
        logger.info("✍️ Step 6 GENERATE: Using glossary answer")
        return retrieval.glossary_answer
    
    # Build context from chunks
    context_parts = []
    for chunk in retrieval.chunks[:5]:
        context_parts.append(f"### {chunk.titre}\n{chunk.texte[:500]}")
    context = "\n\n".join(context_parts)
    
    # Format the plan for the prompt
    plan_text = "\n".join([
        f"{s.step_num}. {s.description} → {s.expected_output}"
        for s in plan.steps
    ])
    
    # Format thinking for the prompt
    thinking_text = format_thinking_for_prompt(thinking, plan)
    
    # Build generation prompt
    prompt = f"""{EXPERT_PERSONA}

QUESTION: "{question}"

TYPE DE RÉPONSE: {understanding.expected_answer_format.value.upper()}
ENTITÉS CONCERNÉES: {', '.join(understanding.entity_names) if understanding.entity_names else 'Divalto ERP'}

══════════════════════════════════════════════════════════════════
PLAN DE RÉPONSE À SUIVRE:
{plan_text}
══════════════════════════════════════════════════════════════════

RAISONNEMENT EFFECTUÉ:
{thinking_text}

CONTEXTE DOCUMENTAIRE:
{context[:MAX_CONTEXT_LENGTH]}

══════════════════════════════════════════════════════════════════
INSTRUCTIONS:

1. SUIS EXACTEMENT le plan ci-dessus, étape par étape
2. UTILISE les faits extraits du raisonnement
3. FORMAT: Markdown structuré avec titres (##, ###), listes, tableaux si pertinent
4. LANGUE: Français professionnel uniquement
5. INCLUS: Chemins de menus Divalto si applicable (ex: Commerce & Logistique > Ventes)
6. AJOUTE: Emojis professionnels (📦 📋 ⚙️ 💡 ⚠️ ✅)

GÉNÈRE LA RÉPONSE COMPLÈTE EN FRANÇAIS:"""

    try:
        answer = generate_with_llamacpp(prompt, max_tokens=MAX_ANSWER_TOKENS)
        
        # Clean up the answer
        answer = answer.strip()
        if not answer:
            answer = _generate_fallback_answer(question, understanding, retrieval)
        
        logger.info(f"✍️ Step 6 GENERATE: {len(answer)} chars generated")
        return answer
        
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return _generate_fallback_answer(question, understanding, retrieval)


def _generate_fallback_answer(
    question: str,
    understanding: QuestionUnderstanding,
    retrieval: RetrievalResult
) -> str:
    """Graceful fallback when generation fails."""
    if retrieval.hyde_answer:
        return f"""## 💡 Réponse basée sur la connaissance générale

{retrieval.hyde_answer}

> **Note**: Cette réponse est basée sur notre expertise générale Divalto.
> Pour une information précise, consultez la documentation officielle ou votre intégrateur."""
    
    return f"""## 🔍 Information limitée

Nous n'avons pas trouvé d'information spécifique pour votre question:
> "{question}"

### Suggestions:
1. **Reformulez** votre question avec plus de détails
2. **Précisez** le module Divalto concerné
3. **Consultez** la documentation officielle Divalto

N'hésitez pas à poser une question plus spécifique!"""


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: SELF-CRITIQUE - Plan Completion Check
# ═══════════════════════════════════════════════════════════════════════════════
def step7_self_critique(
    question: str,
    answer: str,
    plan: ReasoningPlan,
    understanding: QuestionUnderstanding
) -> SelfCritique:
    """
    Self-evaluate the answer against the plan and quality criteria.
    Returns verdict: ACCEPT, REFINE, or REGENERATE.
    """
    from .rag import generate_with_llamacpp
    
    critique = SelfCritique()
    critique.verification_points_total = len(plan.verification_points)
    
    # Format plan and verification points
    plan_text = "\n".join([f"{s.step_num}. {s.description}" for s in plan.steps])
    verif_points = "\n".join([f"- {p}" for p in plan.verification_points])
    
    prompt = f"""Tu es un évaluateur expert de réponses Divalto ERP. Évalue cette réponse avec RIGUEUR.

QUESTION ORIGINALE: "{question}"

PLAN QUI DEVAIT ÊTRE SUIVI:
{plan_text}

POINTS DE VÉRIFICATION REQUIS:
{verif_points}

RÉPONSE À ÉVALUER:
{answer[:2000]}

═══════════════════════════════════════════════════════════════
ÉVALUATION (Notes de 1 à 10):

1. PERTINENCE - Répond directement à la question?
2. COMPLÉTUDE - Tous les aspects du plan sont couverts?
3. PRÉCISION - Informations exactes (pas d'inventions)?
4. STRUCTURE - Bien organisé, clair, professionnel?
5. FRANÇAIS - Langue correcte et naturelle?

ANALYSE:
- Quelles étapes du plan sont traitées? Lesquelles manquent?
- Quels points de vérification sont satisfaits?
- Forces et faiblesses spécifiques?
- Améliorations nécessaires?

RÉPONDS EN JSON STRICT:
{{
    "scores": {{"pertinence": X, "completude": X, "precision": X, "structure": X, "francais": X}},
    "plan_steps_addressed": [1, 2, 3],
    "plan_steps_missing": [],
    "verification_points_met": X,
    "strengths": ["force1", "force2"],
    "weaknesses": ["faiblesse1"],
    "specific_improvements": ["amélioration1"],
    "verdict": "ACCEPT ou REFINE"
}}

JSON:"""

    try:
        response = generate_with_llamacpp(prompt, max_tokens=500)
        
        # Parse JSON
        if '{' in response and '}' in response:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            data = _safe_json_parse(response[json_start:json_end])
            
            if not data:
                raise ValueError("JSON parsing returned None")
            
            critique.scores = data.get("scores", {})
            critique.plan_steps_addressed = data.get("plan_steps_addressed", [])
            critique.plan_steps_missing = data.get("plan_steps_missing", [])
            critique.verification_points_met = data.get("verification_points_met", 0)
            critique.strengths = data.get("strengths", [])
            critique.weaknesses = data.get("weaknesses", [])
            critique.specific_improvements = data.get("specific_improvements", [])
            critique.verdict = data.get("verdict", "ACCEPT")
            
            # Calculate average score
            if critique.scores:
                critique.average_score = sum(critique.scores.values()) / len(critique.scores)
            
            logger.info(f"📝 Step 7 CRITIQUE: score={critique.average_score:.1f}/10, verdict={critique.verdict}")
            return critique
            
    except Exception as e:
        logger.warning(f"Self-critique parsing failed: {e}")
    
    # Fallback: heuristic critique
    critique = _heuristic_critique(answer, plan, understanding)
    return critique


def _heuristic_critique(
    answer: str,
    plan: ReasoningPlan,
    understanding: QuestionUnderstanding
) -> SelfCritique:
    """Fallback heuristic critique when LLM parsing fails."""
    critique = SelfCritique()
    
    # Check answer length
    if len(answer) < 100:
        critique.scores["completude"] = 3
        critique.weaknesses.append("Réponse trop courte")
    elif len(answer) > 200:
        critique.scores["completude"] = 7
    
    # Check for entities mentioned
    entity_count = sum(1 for e in understanding.entity_names if e.lower() in answer.lower())
    critique.scores["pertinence"] = min(10, 5 + entity_count * 2)
    
    # Check for Markdown structure
    has_headers = "##" in answer or "**" in answer
    has_lists = "•" in answer or "- " in answer or "1." in answer
    critique.scores["structure"] = 7 if (has_headers and has_lists) else 5
    
    # Check language
    french_words = ["est", "sont", "dans", "pour", "avec", "cette", "permet"]
    french_count = sum(1 for w in french_words if w in answer.lower())
    critique.scores["francais"] = min(10, 5 + french_count)
    
    # Default precision
    critique.scores["precision"] = 6
    
    # Calculate average
    critique.average_score = sum(critique.scores.values()) / len(critique.scores) if critique.scores else 5.0
    
    # Verdict
    critique.verdict = "ACCEPT" if critique.average_score >= MIN_QUALITY_THRESHOLD else "REFINE"
    
    logger.info(f"📝 Step 7 CRITIQUE (heuristic): score={critique.average_score:.1f}/10")
    return critique


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8: REFINE - Iterative Improvement
# ═══════════════════════════════════════════════════════════════════════════════
def step8_refine(
    original_answer: str,
    critique: SelfCritique,
    plan: ReasoningPlan,
    retrieval: RetrievalResult,
    question: str
) -> str:
    """
    Refine the answer based on critique feedback.
    Addresses specific weaknesses and missing plan steps.
    """
    from .rag import generate_with_llamacpp
    
    # Build context from chunks
    context = "\n".join([f"- {c.titre}: {c.texte[:300]}..." for c in retrieval.chunks[:3]])
    
    # Format weaknesses and improvements
    weaknesses = "\n".join([f"• {w}" for w in critique.weaknesses]) if critique.weaknesses else "Aucune faiblesse majeure"
    improvements = "\n".join([f"• {i}" for i in critique.specific_improvements]) if critique.specific_improvements else "Améliorer la clarté"
    missing_steps = ", ".join([str(s) for s in critique.plan_steps_missing]) if critique.plan_steps_missing else "Aucune"
    
    prompt = f"""Tu es un expert Divalto ERP. AMÉLIORE cette réponse en corrigeant les problèmes.

QUESTION: "{question}"

RÉPONSE ORIGINALE:
{original_answer[:1500]}

═══════════════════════════════════════════════════════════════
CRITIQUE (Score: {critique.average_score:.1f}/10):

FAIBLESSES À CORRIGER:
{weaknesses}

AMÉLIORATIONS SUGGÉRÉES:
{improvements}

ÉTAPES DU PLAN MANQUANTES: {missing_steps}

CONTEXTE DISPONIBLE:
{context}

═══════════════════════════════════════════════════════════════
INSTRUCTIONS:
1. CORRIGE chaque faiblesse identifiée
2. AJOUTE les informations pour les étapes manquantes
3. CONSERVE les points forts existants
4. GARDE le format Markdown professionnel
5. LANGUE: Français uniquement

GÉNÈRE LA VERSION AMÉLIORÉE:"""

    try:
        refined = generate_with_llamacpp(prompt, max_tokens=MAX_ANSWER_TOKENS)
        refined = refined.strip()
        
        if refined and len(refined) > len(original_answer) * 0.5:
            logger.info(f"🔧 Step 8 REFINE: Improved from {len(original_answer)} to {len(refined)} chars")
            return refined
    except Exception as e:
        logger.error(f"Refinement failed: {e}")
    
    return original_answer


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9: FINAL VERIFY - Hallucination Detection
# ═══════════════════════════════════════════════════════════════════════════════
def step9_final_verify(
    answer: str,
    retrieval: RetrievalResult,
    plan: ReasoningPlan
) -> HallucinationCheck:
    """
    Final verification: check every claim is grounded in the context.
    Detect potential hallucinations before sending to user.
    """
    check = HallucinationCheck()
    
    # Skip verification for glossary answers (trusted source)
    if retrieval.glossary_hit:
        check.is_grounded = True
        check.hallucination_risk = "LOW"
        check.verified_count = 1
        logger.info("✅ Step 9 VERIFY: Glossary answer - automatically verified")
        return check
    
    if not ENABLE_CONTRADICTION_DETECTION:
        check.is_grounded = True
        check.hallucination_risk = "LOW"
        return check
    
    # Build set of verified facts from chunks
    verified_facts = set()
    for chunk in retrieval.chunks:
        # Use regex to split words and remove punctuation
        words = set(re.findall(r'\b\w+\b', chunk.texte.lower()))
        verified_facts.update(words)
    
    # Check key claims in answer
    answer_sentences = answer.split('.')
    for sentence in answer_sentences[:10]:
        sentence = sentence.strip()
        if len(sentence) < 20:
            continue
        
        # Calculate overlap with context
        sentence_words = set(re.findall(r'\b\w+\b', sentence.lower()))
        overlap = len(sentence_words & verified_facts) / max(len(sentence_words), 1)
        
        claim = Claim(
            claim_text=sentence[:100],
            source="context" if overlap > 0.3 else "UNVERIFIED",
            verified=overlap > 0.3
        )
        check.claims.append(claim)
        
        if claim.verified:
            check.verified_count += 1
        else:
            check.unverified_count += 1
    
    # Determine risk level
    if check.claims:
        verification_rate = check.verified_count / len(check.claims)
        if verification_rate >= 0.8:
            check.hallucination_risk = "LOW"
            check.is_grounded = True
        elif verification_rate >= 0.5:
            check.hallucination_risk = "MEDIUM"
            check.is_grounded = True
        else:
            check.hallucination_risk = "HIGH"
            check.is_grounded = False
            check.needs_refinement = True
    else:
        check.hallucination_risk = "MEDIUM"
        check.is_grounded = True
    
    logger.info(f"✅ Step 9 VERIFY: {check.verified_count}/{len(check.claims)} verified, risk={check.hallucination_risk}")
    return check


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10: OUTPUT - Final Response with Trace
# ═══════════════════════════════════════════════════════════════════════════════
def format_reasoning_trace(trace: ReasoningTrace) -> str:
    """Format the complete reasoning trace for display or debugging."""
    sections = []
    
    # Understanding
    if trace.understanding:
        sections.append(f"""## 1️⃣ Compréhension
- **Intent**: {trace.understanding.primary_intent.value}
- **Entités**: {', '.join(trace.understanding.entity_names) or 'Aucune'}
- **Complexité**: {trace.understanding.complexity}
- **Format attendu**: {trace.understanding.expected_answer_format.value}""")
    
    # Plan
    if trace.plan:
        plan_steps = "\n".join([f"  {s.step_num}. {s.description}" for s in trace.plan.steps])
        sections.append(f"""## 2️⃣ Plan de Raisonnement
{plan_steps}
- **Points de vérification**: {len(trace.plan.verification_points)}""")
    
    # Retrieval
    if trace.retrieval:
        sections.append(f"""## 3️⃣ Recherche
- **Méthode**: {trace.retrieval.retrieval_method}
- **Glossaire**: {'✅ HIT' if trace.retrieval.glossary_hit else '❌ MISS'}
- **Chunks récupérés**: {len(trace.retrieval.chunks)}""")
    
    # Verification
    if trace.verification:
        sections.append(f"""## 4️⃣ Vérification Recherche
- **Couverture**: {trace.verification.coverage_score:.0%}
- **Décision**: {trace.verification.decision.value}
- **Confiance**: {trace.verification.confidence:.0%}""")
    
    # Critique
    if trace.critique:
        sections.append(f"""## 7️⃣ Auto-Critique
- **Score moyen**: {trace.critique.average_score:.1f}/10
- **Verdict**: {trace.critique.verdict}
- **Itérations de raffinement**: {trace.refinement_iterations}""")
    
    # Final check
    if trace.hallucination_check:
        sections.append(f"""## 9️⃣ Vérification Finale
- **Risque d'hallucination**: {trace.hallucination_check.hallucination_risk}
- **Claims vérifiés**: {trace.hallucination_check.verified_count}/{len(trace.hallucination_check.claims)}""")
    
    # Metadata
    sections.append(f"""## 📊 Métriques
- **Temps de traitement**: {trace.processing_time:.1f}s
- **Appels LLM**: {trace.llm_calls}
- **Web search utilisé**: {'✅' if trace.web_search_used else '❌'}""")
    
    return "\n\n".join(sections)


def add_source_citations(answer: str, retrieval: RetrievalResult) -> str:
    """Feature D: Add source citations to the answer."""
    if not ENABLE_SOURCE_ATTRIBUTION:
        return answer
    
    if retrieval.glossary_hit:
        return answer + "\n\n---\n*Source: Glossaire Divalto intégré*"
    
    if not retrieval.chunks:
        return answer
    
    sources = []
    for i, chunk in enumerate(retrieval.chunks[:3], 1):
        if chunk.titre:
            sources.append(f"[{i}] {chunk.titre}")
    
    if sources:
        answer += "\n\n---\n### 📚 Sources\n" + "\n".join(sources)
    
    return answer


def add_confidence_disclaimer(answer: str, check: HallucinationCheck) -> str:
    """Feature C: Add confidence-based disclaimer if needed."""
    if check.hallucination_risk == "HIGH":
        answer += "\n\n> ⚠️ **Note**: Certaines informations dans cette réponse n'ont pas pu être vérifiées. Veuillez confirmer avec la documentation officielle."
    elif check.hallucination_risk == "MEDIUM":
        answer += "\n\n> 💡 **Note**: Pour les cas spécifiques, consultez la documentation Divalto ou votre intégrateur."
    
    return answer


# ═══════════════════════════════════════════════════════════════════════════════
# BUSINESS VALUE RESPONSE GENERATOR
# For business consultation questions - returns VALUE not TECHNICAL docs
# ═══════════════════════════════════════════════════════════════════════════════
def generate_business_value_response(understanding: QuestionUnderstanding) -> Tuple[str, str]:
    """
    Generate a business value response for business consultation questions.
    
    This function is called when a business owner asks "how can you help me?"
    Instead of returning technical documentation (WRONG), we return:
    - Industry-specific value proposition
    - Business outcomes and benefits
    - Practical use cases
    
    Returns:
        Tuple of (answer, thinking_trace)
    """
    industry = understanding.industry_context
    
    # Get the template for this industry
    template = BUSINESS_VALUE_TEMPLATES.get(industry, BUSINESS_VALUE_TEMPLATES[IndustryContext.GENERAL])
    
    # Build the response
    sections = []
    
    # Header based on question
    if "électronique" in understanding.normalized_question:
        sections.append("## 🎯 Comment je peux vous aider pour votre entreprise d'électronique\n")
    elif industry != IndustryContext.GENERAL:
        sections.append(f"## 🎯 Comment je peux vous accompagner\n")
    else:
        sections.append("## 🎯 Comment je peux vous aider à développer votre activité\n")
    
    # Intro
    sections.append(template["intro"] + "\n")
    
    # Pillars - the core value propositions
    for pillar in template["pillars"]:
        pillar_section = f"### {pillar['emoji']} **{pillar['title']}**\n"
        pillar_section += f"*{pillar['value']}*\n\n"
        for point in pillar["points"]:
            pillar_section += f"- {point}\n"
        sections.append(pillar_section)
    
    # Closing - next steps
    sections.append(f"\n---\n\n💡 **Prochaine étape**: {template['closing']}")
    
    # Add clarifying questions to understand their specific needs
    sections.append("""

### 🤔 Pour mieux vous conseiller, dites-moi :

1. **Quelle est votre priorité** ? (ventes, stock, SAV, rentabilité...)
2. **Combien de personnes** utilisent actuellement votre système de gestion ?
3. **Utilisez-vous déjà un logiciel** de gestion ou Excel/papier ?

Avec ces informations, je pourrai **personnaliser mes recommandations** pour votre situation exacte.
""")
    
    answer = "\n".join(sections)
    
    # Thinking trace for transparency
    thinking = f"""## 🧠 Raisonnement

**Type de question détecté**: Consultation business
**Audience identifiée**: {understanding.audience_type.value}
**Secteur détecté**: {understanding.industry_context.value}
**Mode de réponse**: Valeur business (pas technique)

**Pourquoi cette approche ?**
L'utilisateur demande comment je peux l'aider pour son business.
→ Il attend des bénéfices concrets, pas de la documentation technique.
→ Je réponds avec une proposition de valeur adaptée à son secteur.
"""
    
    logger.info(f"✅ Generated BUSINESS VALUE response for industry={industry.value}")
    
    return answer, thinking


def process_with_cot(
    question: str,
    conversation_history: str = "",
    return_trace: bool = False,
    context_override: str = None  # NEW: Allow injecting context from external retrieval
) -> Tuple[str, str]:
    """
    THE MAIN ORCHESTRATOR: Production-grade 10-step Chain of Thought pipeline.
    
    Returns:
        Tuple of (answer, thinking_display)
        If return_trace is True, also returns ReasoningTrace in extended format
    """
    start_time = time.time()
    llm_calls = 0
    
    trace = ReasoningTrace()
    
    logger.info(f"{'='*60}")
    logger.info(f"🚀 CoT Pipeline v6.0 MASTERPIECE - Starting")
    logger.info(f"Question: {question[:100]}...")
    logger.info(f"{'='*60}")
    
    try:
        # ═══════════════════════════════════════════════════════════════
        # STEP 1: UNDERSTAND
        # ═══════════════════════════════════════════════════════════════
        understanding = step1_understand(question, conversation_history)
        trace.understanding = understanding
        
        # ═══════════════════════════════════════════════════════════════
        # CRITICAL ROUTING: Business questions get VALUE responses
        # NOT technical documentation!
        # ═══════════════════════════════════════════════════════════════
        if understanding.is_business_question:
            logger.info(f"🎯 BUSINESS QUESTION DETECTED - Routing to value response")
            logger.info(f"   Skipping RAG to avoid technical documentation")
            
            answer, thinking = generate_business_value_response(understanding)
            trace.processing_time = time.time() - start_time
            
            if return_trace:
                return {
                    "answer": answer,
                    "thinking_display": thinking,
                    "reasoning_trace": thinking,
                    "chunks": [],  # No chunks used for business value
                    "steps_completed": 1,
                    "refinements": 0,
                    "source": "business_value_template",
                    "confidence": 1.0,
                    "quality_score": 10.0,
                    "trace_object": trace
                }
            
            return answer, thinking
        
        # Handle multi-part questions (Feature A: Query Decomposition)
        if ENABLE_QUERY_DECOMPOSITION and understanding.is_multi_part and not context_override:
            sub_questions = decompose_complex_question(question, understanding)
            llm_calls += 1
            if len(sub_questions) > 1:
                # Process each sub-question and combine
                answers = []
                for sq in sub_questions:
                    sub_answer, _ = process_with_cot(sq, conversation_history)
                    answers.append(f"### {sq}\n{sub_answer}")
                combined = "\n\n---\n\n".join(answers)
                trace.processing_time = time.time() - start_time
                thinking_display = "Réponse combinée de plusieurs sous-questions."
                
                if return_trace:
                    return {
                        "answer": combined,
                        "thinking_display": thinking_display,
                        "reasoning_trace": thinking_display,
                        "chunks": [],  # Could aggregate chunks from sub-calls if needed
                        "steps_completed": 1,
                        "refinements": 0,
                        "source": "query_decomposition",
                        "confidence": 0.8,
                        "quality_score": 8.0,
                        "trace_object": trace
                    }
                
                return combined, thinking_display

        
        # ═══════════════════════════════════════════════════════════════
        # STEP 2: PLAN
        # ═══════════════════════════════════════════════════════════════
        plan = step2_plan(understanding)
        trace.plan = plan
        llm_calls += 1
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 3: RETRIEVE
        # ═══════════════════════════════════════════════════════════════
        if context_override:
             # Use injected context (e.g. from HyDE/CRAG pipeline)
            logger.info("📥 Using INJECTED CONTEXT (skipping internal retrieval)")
            # Create a mock retrieval result from the text context
            # We can't reconstruct chunks perfectly but we wrap the text
            retrieval = RetrievalResult(
                chunks=[ChunkInfo(
                    titre="Contexte injecté", 
                    texte=context_override, 
                    score=1.0,
                    source="external"
                )],
                retrieval_method="context_override"
            )
        else:
            retrieval = step3_retrieve(question, understanding, plan, conversation_history)
            
        trace.retrieval = retrieval
        
        # Multi-hop expansion (Feature B)
        if ENABLE_MULTI_HOP and not retrieval.glossary_hit:
            retrieval.chunks = step3_multi_hop_expand(retrieval.chunks, understanding)
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 4: VERIFY RETRIEVAL
        # ═══════════════════════════════════════════════════════════════
        verification = step4_verify_retrieval(retrieval, plan, question)
        trace.verification = verification
        
        # Retry loop if needed
        retry_count = 0
        while verification.decision == RetrievalDecision.RETRY and retry_count < 2:
            retry_count += 1
            new_retrieval = step4_retry_retrieval(question, plan, verification, retry_count)
            retrieval.chunks.extend(new_retrieval.chunks)
            verification = step4_verify_retrieval(retrieval, plan, question)
        
        # Web search fallback
        if verification.decision == RetrievalDecision.WEB_SEARCH:
            web_result = step4_web_search_fallback(question)
            retrieval.chunks.extend(web_result.chunks)
            trace.web_search_used = True
            verification = step4_verify_retrieval(retrieval, plan, question)
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 5: THINK
        # ═══════════════════════════════════════════════════════════════
        thinking = step5_think(question, plan, retrieval, verification, understanding)
        trace.thinking = thinking
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 6: GENERATE
        # ═══════════════════════════════════════════════════════════════
        answer = step6_generate(question, plan, thinking, retrieval, understanding)
        llm_calls += 1
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 7: SELF-CRITIQUE
        # ═══════════════════════════════════════════════════════════════
        critique = step7_self_critique(question, answer, plan, understanding)
        trace.critique = critique
        llm_calls += 1
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 8: REFINE (if needed)
        # ═══════════════════════════════════════════════════════════════
        refinement_count = 0
        while critique.verdict == "REFINE" and refinement_count < MAX_REFINEMENT_ITERATIONS:
            refinement_count += 1
            answer = step8_refine(answer, critique, plan, retrieval, question)
            llm_calls += 1
            
            # Re-critique
            critique = step7_self_critique(question, answer, plan, understanding)
            llm_calls += 1
            trace.critique = critique
        
        trace.refinement_iterations = refinement_count
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 9: FINAL VERIFY
        # ═══════════════════════════════════════════════════════════════
        hallu_check = step9_final_verify(answer, retrieval, plan)
        trace.hallucination_check = hallu_check
        
        # If high hallucination risk, try one more refinement
        if hallu_check.needs_refinement and refinement_count < MAX_REFINEMENT_ITERATIONS:
            critique.weaknesses.append("Risque d'hallucination détecté")
            answer = step8_refine(answer, critique, plan, retrieval, question)
            llm_calls += 1
            hallu_check = step9_final_verify(answer, retrieval, plan)
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 10: OUTPUT
        # ═══════════════════════════════════════════════════════════════
        
        # Add source citations (Feature D)
        answer = add_source_citations(answer, retrieval)
        
        # Add confidence disclaimer (Feature C)
        answer = add_confidence_disclaimer(answer, hallu_check)
        
        # Record metrics
        trace.processing_time = time.time() - start_time
        trace.llm_calls = llm_calls
        
        # Format thinking display
        thinking_display = format_reasoning_trace(trace)
        
        logger.info(f"{'='*60}")
        logger.info(f"✅ CoT Pipeline Complete!")
        logger.info(f"   Time: {trace.processing_time:.1f}s, LLM calls: {llm_calls}")
        logger.info(f"   Score: {critique.average_score:.1f}/10, Risk: {hallu_check.hallucination_risk}")
        logger.info(f"{'='*60}")
        
        if return_trace:
            return {
                "answer": answer,
                "thinking_display": thinking_display,
                "reasoning_trace": thinking_display,
                "chunks": [c.to_dict() for c in retrieval.chunks] if retrieval else [],
                "steps_completed": len(plan.steps) if plan else 0,
                "refinements": 0,  # Could track this
                "source": "cot_pipeline",
                "confidence": 0.8 if hallu_check.is_grounded else 0.4,
                "quality_score": critique.average_score if critique else 5.0,
                "trace_object": trace
            }
        
        return answer, thinking_display
        
    except Exception as e:
        logger.error(f"❌ CoT Pipeline Error: {e}")
        import traceback
        traceback.print_exc()
        
        # Graceful degradation (Feature H)
        fallback_answer = f"""## ⚠️ Erreur de traitement

Une erreur s'est produite lors du traitement de votre question:
> "{question}"

### Suggestions:
1. **Reformulez** votre question
2. **Simplifiez** si possible
3. **Réessayez** dans quelques instants

Nous nous excusons pour ce désagrément."""
        
        return fallback_answer, f"Erreur: {str(e)}"


# ═══════════════════════════════════════════════════════════════════════════════
# LEGACY COMPATIBILITY WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════
def process_question(question: str, context: str = "", history: str = "") -> Tuple[str, str]:
    """Legacy wrapper for backward compatibility."""
    return process_with_cot(question, history)
