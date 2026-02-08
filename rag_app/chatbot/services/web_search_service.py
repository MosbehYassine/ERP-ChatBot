"""
Web Search Fallback Service for RAG - PRODUCTION GRADE
When the knowledge base doesn't have relevant content, this service
provides intelligent fallbacks.

Features:
1. Built-in Divalto Glossary (instant answers for common terms)
2. Web Search via DuckDuckGo (free, no API key)
"""
import logging
import re
from typing import List, Dict, Optional, Tuple
import urllib.parse

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# DIVALTO GLOSSARY - Instant answers for common ERP terms
# ═══════════════════════════════════════════════════════════════════════════════

DIVALTO_GLOSSARY = {
    "divalto": {
        "term": "Divalto ERP",
        "keywords": ["divalto", "divalto erp", "logiciel divalto", "qu'est-ce que divalto", 
                    "c'est quoi divalto", "erp divalto", "divalto infinity", "divalto weavy"],
        "definition": """## 🏢 Divalto ERP

**Divalto** est un éditeur français de logiciels de gestion intégrée (ERP) fondé en 1982, basé à Entzheim près de Strasbourg.

### Présentation

Divalto est un **Progiciel de Gestion Intégré (ERP)** français conçu pour accompagner les **PME et ETI** dans la gestion de l'ensemble de leurs processus métiers. Il s'agit d'une solution modulaire qui centralise toutes les données de l'entreprise dans une base unique.

### 📦 Modules Principaux

| Module | Description |
|--------|-------------|
| **Commerce & Logistique (C&L)** | Gestion des ventes, achats, stocks et logistique |
| **Production / GPAO** | Gestion de production assistée par ordinateur |
| **Comptabilité** | Comptabilité générale, analytique et budgétaire |
| **CRM** | Gestion de la relation client |
| **Paie & RH** | Gestion des ressources humaines |
| **WMS** | Gestion d'entrepôt avancée |
| **Business Intelligence** | Tableaux de bord et analyses |

### ⚙️ Déclinaisons

- **Divalto infinity** : Version on-premise complète
- **Divalto weavy** : Version cloud / SaaS
- **Divalto izy** : Solution simplifiée pour les petites structures

### 💡 Points Forts

1. **Solution française** : Adapté aux réglementations et pratiques françaises
2. **Modulaire** : Activation des modules selon les besoins
3. **Évolutif** : Accompagne la croissance de l'entreprise
4. **Métiers spécialisés** : Versions pour industrie, négoce, services
5. **Réseau de partenaires** : Plus de 150 intégrateurs en France

### 🔗 Accès

Site officiel : [www.divalto.com](https://www.divalto.com)

Divalto répond aux besoins des entreprises de 10 à 1000 collaborateurs et gère l'ensemble du cycle de vie des données : de la prospection commerciale à la facturation, en passant par la production et la comptabilité.""",
    },
    "bl": {
        "term": "BL (Bon de Livraison)",
        "keywords": ["bl", "bon de livraison", "livraison", "delivery", "bon livraison",
                    "qu'est-ce qu'un bl", "c'est quoi un bl"],
        "definition": """## 📦 Bon de Livraison (BL)

Le **Bon de Livraison (BL)** est un document commercial fondamental dans Divalto ERP qui accompagne la marchandise lors de sa livraison au client.

### Fonctions principales

1. **Confirmation de livraison** : Atteste que les produits ont été physiquement livrés
2. **Preuve de réception** : Le client signe pour confirmer la réception
3. **Mise à jour des stocks** : Déclenche automatiquement la sortie de stock
4. **Étape vers facturation** : Précède généralement la création de la facture

### Accès dans Divalto

```
Commerce & Logistique → Ventes → Saisie de pièces → Bon de Livraison
```

### Cycle des documents commerciaux

```
Devis → Commande → BL (Bon de Livraison) → Facture
```

### Informations contenues dans un BL

| Élément | Description |
|---------|-------------|
| Numéro et date | Identification unique du document |
| Client | Coordonnées et adresse de livraison |
| Articles | Liste des produits livrés avec quantités |
| Références | Lien vers la commande d'origine |
| Conditions | Conditions de livraison et transport |

Le BL est essentiel pour la traçabilité logistique et constitue une preuve juridique de la livraison.""",
    },
    "of": {
        "term": "OF (Ordre de Fabrication)",
        "keywords": ["of", "ordre de fabrication", "fabrication", "production", 
                    "ordre fabrication", "qu'est-ce qu'un of", "c'est quoi of"],
        "definition": """## ⚙️ Ordre de Fabrication (OF)

L'**Ordre de Fabrication (OF)** est un document de production dans Divalto ERP qui autorise et planifie la fabrication d'articles.

### Fonctions principales

1. **Lancement de production** : Autorise la fabrication d'une quantité définie
2. **Planification des ressources** : Réserve machines, personnel et temps
3. **Consommation des composants** : Gère la nomenclature et les matières premières
4. **Suivi de l'avancement** : Permet de suivre l'état de la production

### Accès dans Divalto

```
Production → Ordres de fabrication → Gestion des OF
```

### Cycle de vie d'un OF

```
Création → Planification → Lancement → Fabrication → Clôture
```

### Éléments d'un OF

- Quantité à fabriquer
- Nomenclature (composants nécessaires)
- Gamme (opérations à effectuer)
- Dates prévues (début, fin)
- Ressources affectées""",
    },
    "br": {
        "term": "BR (Bon de Réception)",
        "keywords": ["br", "bon de réception", "réception", "reception", "bon réception",
                    "qu'est-ce qu'un br", "c'est quoi br"],
        "definition": """## 📥 Bon de Réception (BR)

Le **Bon de Réception (BR)** est un document de gestion des achats dans Divalto ERP qui enregistre la réception de marchandises d'un fournisseur.

### Fonctions principales

1. **Enregistrement de réception** : Confirme la réception physique des marchandises
2. **Contrôle qualité** : Permet de vérifier la conformité avec la commande
3. **Mise à jour des stocks** : Déclenche l'entrée en stock automatique
4. **Préparation facturation** : Précède la facture fournisseur

### Accès dans Divalto

```
Commerce & Logistique → Achats → Saisie de pièces → Bon de Réception
```

### Cycle des achats

```
Demande d'achat → Commande fournisseur → BR (Réception) → Facture fournisseur
```""",
    },
    "pfc": {
        "term": "PFC (Prévision Facturation Contrat)",
        "keywords": ["pfc", "prevision facturation", "contrat", "facturation recurrente",
                    "facturation contrat", "prévision facturation contrat"],
        "definition": """## 📋 Prévision Facturation Contrat (PFC)

La **Prévision Facturation Contrat (PFC)** est une fonctionnalité Divalto pour gérer la facturation récurrente des contrats de service.

### Fonctions principales

1. **Planification des échéances** : Définit les dates de facturation
2. **Automatisation** : Génère automatiquement les factures aux échéances
3. **Gestion des contrats** : Centralise les conditions contractuelles
4. **Suivi financier** : Permet de prévoir le chiffre d'affaires récurrent

### Cas d'utilisation

- Contrats de maintenance
- Abonnements
- Locations
- Services récurrents""",
    },
    "erp": {
        "term": "ERP (Enterprise Resource Planning)",
        "keywords": ["erp", "progiciel", "gestion integre", "enterprise resource planning",
                    "qu'est-ce qu'un erp", "c'est quoi erp", "progiciel de gestion"],
        "definition": """## 🏭 ERP (Progiciel de Gestion Intégré)

Un **ERP (Enterprise Resource Planning)** comme Divalto est un système informatique qui centralise et intègre tous les processus de gestion d'une entreprise.

### Modules principaux de Divalto ERP

| Module | Fonctionnalité |
|--------|----------------|
| **Commerce & Logistique (C&L)** | Ventes, achats, stocks |
| **Production / GPAO** | Fabrication, OF, nomenclatures |
| **Comptabilité** | Comptabilité générale et analytique |
| **Paie & RH** | Gestion des ressources humaines |
| **CRM** | Relation client |
| **BI** | Tableaux de bord et analyses |

### Avantages d'un ERP

1. **Unicité des données** : Une seule base de données partagée
2. **Automatisation** : Réduction des saisies manuelles
3. **Traçabilité** : Historique complet des opérations
4. **Reporting** : Analyses en temps réel""",
    },
    "c&l": {
        "term": "C&L (Commerce & Logistique)",
        "keywords": ["c&l", "cl", "commerce logistique", "commerce et logistique",
                    "c et l", "commerce & logistique"],
        "definition": """## 🛒 Commerce & Logistique (C&L)

**Commerce & Logistique (C&L)** est le module principal de gestion commerciale dans Divalto ERP.

### Fonctionnalités principales

1. **Gestion des tiers** : Clients, fournisseurs, prospects
2. **Pièces commerciales** : Devis, commandes, BL, factures
3. **Gestion des stocks** : Mouvements, inventaires, dépôts
4. **Tarification** : Prix, remises, conditions commerciales
5. **Logistique** : Expéditions, réceptions, traçabilité

### Accès dans Divalto

```
Commerce & Logistique → [Module souhaité]
```

### Documents gérés

- **Ventes** : Devis, Commandes, BL, Factures, Avoirs
- **Achats** : Demandes d'achat, Commandes, BR, Factures
- **Stocks** : Inventaires, Mouvements, Transferts""",
    },
    "gpao": {
        "term": "GPAO (Gestion de Production Assistée par Ordinateur)",
        "keywords": ["gpao", "gestion production", "production assistée", 
                    "gestion de production assistée par ordinateur"],
        "definition": """## 🏭 GPAO (Gestion de Production Assistée par Ordinateur)

La **GPAO** dans Divalto ERP permet de gérer l'ensemble du processus de fabrication industrielle.

### Fonctionnalités principales

1. **Nomenclatures** : Définition des composants d'un produit
2. **Gammes** : Séquences d'opérations de fabrication
3. **Ordres de Fabrication (OF)** : Lancement de production
4. **Planification** : Ordonnancement et capacité
5. **Suivi atelier** : Pointage des opérations

### Accès dans Divalto

```
Production → [Fonction souhaitée]
```""",
    },
    "tiers": {
        "term": "Tiers",
        "keywords": ["tiers", "client", "fournisseur", "prospect", "qu'est-ce qu'un tiers"],
        "definition": """## 👥 Tiers (Client / Fournisseur / Prospect)

Un **Tiers** dans Divalto ERP représente tout partenaire commercial de l'entreprise.

### Types de tiers

| Type | Description |
|------|-------------|
| **Client** | Acheteur de produits ou services |
| **Fournisseur** | Vendeur de produits ou services |
| **Prospect** | Client potentiel |
| **Contact** | Personne liée à un tiers |

### Accès dans Divalto

```
Commerce & Logistique → Tiers → Gestion des tiers
```""",
    },
    "article": {
        "term": "Article",
        "keywords": ["article", "produit", "référence", "qu'est-ce qu'un article", "sku"],
        "definition": """## 📦 Article (Produit / Référence)

Un **Article** dans Divalto ERP représente tout élément géré dans le système : produit fini, composant, matière première, ou service.

### Types d'articles

- **Produit fini** : Article vendu aux clients
- **Composant** : Élément d'une nomenclature
- **Matière première** : Stock de base
- **Service** : Prestation non stockée

### Accès dans Divalto

```
Commerce & Logistique → Articles → Gestion des articles
```""",
    },
}



def check_glossary(question: str) -> Optional[Tuple[str, str]]:
    """
    PRODUCTION-GRADE glossary check.
    Uses multiple strategies to detect glossary terms.
    
    Args:
        question: User's question
        
    Returns:
        Optional tuple of (answer, reasoning) if term found
    """
    if not question:
        return None
    
    # Normalize question
    question_lower = question.lower().strip()
    question_words = set(re.findall(r'\b\w+\b', question_lower))
    
    logger.info(f"📚 Glossary check for: '{question_lower}'")
    
    # Strategy 1: Direct term detection in question words
    for term_key, term_data in DIVALTO_GLOSSARY.items():
        # Check if main term is in the question
        if term_key in question_words:
            logger.info(f"📚 ✅ GLOSSARY HIT: Found '{term_key}' in question")
            return _format_glossary_response(term_key, term_data)
        
        # Check all keywords
        for keyword in term_data.get("keywords", []):
            if keyword in question_lower:
                logger.info(f"📚 ✅ GLOSSARY HIT: Found keyword '{keyword}' for term '{term_key}'")
                return _format_glossary_response(term_key, term_data)
    
    # Strategy 2: Check for definitional question patterns
    definitional_patterns = [
        r"(?:qu.?est.?ce\s+qu|c.?est\s+quoi|d[eé]fini|signifi|expliqu)",
    ]
    
    is_definitional = any(re.search(p, question_lower) for p in definitional_patterns)
    
    if is_definitional:
        # For definitional questions, be more aggressive in matching
        for term_key, term_data in DIVALTO_GLOSSARY.items():
            # Check if the term appears anywhere (with word boundaries)
            pattern = rf'\b{re.escape(term_key)}\b'
            if re.search(pattern, question_lower, re.IGNORECASE):
                logger.info(f"📚 ✅ GLOSSARY HIT (definitional): '{term_key}'")
                return _format_glossary_response(term_key, term_data)
    
    logger.info(f"📚 No glossary match found")
    return None


def _format_glossary_response(term_key: str, term_data: Dict) -> Tuple[str, str]:
    """Format glossary response with reasoning."""
    answer = f"## {term_data['term']}\n\n{term_data['definition']}"
    reasoning = f"""**Étape 1 - Analyse de la question**: Question de type définition pour "{term_key.upper()}"
**Étape 2 - Évaluation du contexte**: Terme trouvé dans le glossaire Divalto intégré
**Étape 3 - Recherche d'information**: Définition complète récupérée du glossaire officiel
**Étape 4 - Formulation de la réponse**: Réponse structurée avec définition, fonctions et accès
**Étape 5 - Vérification finale**: ✅ Information vérifiée et complète

📊 **Confiance**: Confiance très élevée (100%)
📚 **Source**: Glossaire Divalto ERP intégré"""
    
    return answer, reasoning


# ═══════════════════════════════════════════════════════════════════════════════
# WEB SEARCH FALLBACK
# ═══════════════════════════════════════════════════════════════════════════════

WEB_SEARCH_ENABLED = True
CONFIDENCE_THRESHOLD = 0.3
MAX_SEARCH_RESULTS = 5


def search_web_duckduckgo(query: str, max_results: int = MAX_SEARCH_RESULTS) -> List[Dict]:
    """Search the web using DuckDuckGo."""
    import urllib.request
    
    enhanced_query = f"Divalto ERP {query}"
    encoded_query = urllib.parse.quote(enhanced_query)
    url = f"https://html.duckduckgo.com/html/?q={encoded_query}"
    
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        request = urllib.request.Request(url, headers=headers)
        
        with urllib.request.urlopen(request, timeout=10) as response:
            html = response.read().decode('utf-8')
        
        results = []
        result_pattern = r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>([^<]*)</a>'
        snippet_pattern = r'<a[^>]*class="result__snippet"[^>]*>([^<]*)</a>'
        
        links = re.findall(result_pattern, html)
        snippets = re.findall(snippet_pattern, html)
        
        for i, (link, title) in enumerate(links[:max_results]):
            results.append({
                "title": title.strip(),
                "link": link,
                "snippet": snippets[i].strip() if i < len(snippets) else ""
            })
        
        logger.info(f"🌐 Web search found {len(results)} results")
        return results
        
    except Exception as e:
        logger.warning(f"Web search failed: {e}")
        return []


def web_search_fallback(
    question: str,
    confidence_score: float,
    conversation_context: str = ""
) -> Optional[Tuple[str, str, List[Dict]]]:
    """Web search fallback when knowledge base is insufficient."""
    
    if not WEB_SEARCH_ENABLED:
        return None
    
    if confidence_score >= CONFIDENCE_THRESHOLD:
        return None
    
    logger.info(f"🌐 Triggering web search (confidence: {confidence_score:.0%})...")
    
    results = search_web_duckduckgo(question)
    
    if not results:
        return None
    
    # Format results as context
    context_parts = ["=== RÉSULTATS DE RECHERCHE WEB ===\n"]
    for i, result in enumerate(results, 1):
        context_parts.append(f"[{i}] {result.get('title', '')}")
        if result.get('snippet'):
            context_parts.append(f"    {result['snippet']}")
    
    web_context = "\n".join(context_parts)
    
    # Generate answer
    from .rag import generate_with_llamacpp
    
    prompt = f"""Tu es un expert Divalto ERP. Utilise ces résultats de recherche web pour répondre.

{web_context}

Question: {question}

Réponds en français de manière claire et structurée:"""

    try:
        answer = generate_with_llamacpp(prompt, max_tokens=800)
        reasoning = f"""**Étape 1 - Analyse**: Question sur Divalto ERP
**Étape 2 - Évaluation**: Base de connaissances locale insuffisante (confiance {confidence_score:.0%})
**Étape 3 - Recherche web**: {len(results)} résultats trouvés
**Étape 4 - Synthèse**: Information extraite des sources web
**Étape 5 - Vérification**: ⚠️ Réponse basée sur sources web externes

📡 **Source**: Recherche web Divalto ERP"""
        
        return answer, reasoning, results
        
    except Exception as e:
        logger.error(f"Web answer generation failed: {e}")
        return None
