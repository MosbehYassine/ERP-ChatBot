"""
Semantic Cache Service - Feature I Implementation
Provides intelligent caching for Q&A pairs to reduce redundant LLM calls.

This service:
1. Checks if a semantically similar question has been answered before
2. Returns cached answer if similarity > 92%
3. Stores new high-quality answers in cache
4. Updates cache based on user feedback
5. Invalidates cache entries with negative feedback
"""
import logging
import hashlib
import pickle
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Configuration
SIMILARITY_THRESHOLD = 0.92  # 92% similarity for cache hit
MIN_QUALITY_FOR_CACHE = 6.0  # Minimum self-critique score to cache
CACHE_ENABLED = True


def get_cache_hit(question: str) -> Optional[Tuple[str, str]]:
    """
    Check if there's a cached answer for this question.
    
    Args:
        question: User's question
        
    Returns:
        Tuple of (answer, thinking_trace) if cache hit, None otherwise
    """
    if not CACHE_ENABLED:
        return None
    
    try:
        from ..models import SemanticCache
        from .advanced_rag import compute_question_similarity
        
        # Step 1: Quick hash lookup
        question_hash = SemanticCache.create_hash(question)
        exact_match = SemanticCache.objects.filter(
            question_hash=question_hash,
            is_valid=True
        ).first()
        
        if exact_match:
            logger.info(f"💾 CACHE HIT (exact): {exact_match.question[:50]}...")
            exact_match.increment_hit()
            return exact_match.answer, exact_match.thinking_trace or ""
        
        # Step 2: Semantic similarity check (more expensive)
        # Only check recent, high-quality entries
        candidates = SemanticCache.objects.filter(
            is_valid=True,
            quality_score__gte=MIN_QUALITY_FOR_CACHE
        ).order_by('-positive_feedback', '-hit_count')[:20]
        
        for cached in candidates:
            try:
                similarity = compute_question_similarity(question, cached.question)
                if similarity >= SIMILARITY_THRESHOLD:
                    logger.info(f"💾 CACHE HIT (semantic): {similarity:.0%} match")
                    cached.increment_hit()
                    return cached.answer, cached.thinking_trace or ""
            except Exception as e:
                logger.warning(f"Similarity check failed: {e}")
                continue
        
        logger.info("💾 CACHE MISS")
        return None
        
    except Exception as e:
        logger.warning(f"Cache lookup failed: {e}")
        return None


def store_in_cache(
    question: str,
    answer: str,
    thinking_trace: str = "",
    quality_score: float = 0.0,
    confidence_score: float = 0.0
) -> bool:
    """
    Store a Q&A pair in the cache.
    
    Args:
        question: User's question
        answer: Generated answer
        thinking_trace: Optional reasoning trace
        quality_score: Self-critique score (0-10)
        confidence_score: Confidence level (0-1)
        
    Returns:
        True if stored successfully
    """
    if not CACHE_ENABLED:
        return False
    
    # Only cache high-quality answers
    if quality_score < MIN_QUALITY_FOR_CACHE:
        logger.info(f"💾 Not caching: quality {quality_score:.1f} < {MIN_QUALITY_FOR_CACHE}")
        return False
    
    try:
        from ..models import SemanticCache
        from .rag import embed_query
        
        question_hash = SemanticCache.create_hash(question)
        
        # Check if we already have this exact question
        existing = SemanticCache.objects.filter(question_hash=question_hash).first()
        
        if existing:
            # Update if new answer is better quality
            if quality_score > existing.quality_score:
                existing.answer = answer
                existing.thinking_trace = thinking_trace
                existing.quality_score = quality_score
                existing.confidence_score = confidence_score
                existing.is_valid = True  # Re-validate if it was invalid
                existing.save()
                logger.info(f"💾 Cache UPDATED: quality {existing.quality_score:.1f} -> {quality_score:.1f}")
            return True
        
        # Create new cache entry
        try:
            embedding = embed_query(question)
            embedding_bytes = pickle.dumps(embedding)
        except Exception:
            embedding_bytes = None
        
        SemanticCache.objects.create(
            question=question,
            question_hash=question_hash,
            question_embedding=embedding_bytes,
            answer=answer,
            thinking_trace=thinking_trace,
            quality_score=quality_score,
            confidence_score=confidence_score
        )
        
        logger.info(f"💾 Cache STORED: quality={quality_score:.1f}")
        return True
        
    except Exception as e:
        logger.error(f"Cache storage failed: {e}")
        return False


def update_cache_feedback(question: str, is_positive: bool) -> bool:
    """
    Update cache entry based on user feedback.
    
    Args:
        question: The question that was asked
        is_positive: True for 👍, False for 👎
        
    Returns:
        True if feedback was recorded
    """
    try:
        from ..models import SemanticCache
        
        question_hash = SemanticCache.create_hash(question)
        cached = SemanticCache.objects.filter(question_hash=question_hash).first()
        
        if cached:
            cached.add_feedback(is_positive)
            logger.info(f"💾 Cache feedback recorded: {'👍' if is_positive else '👎'}")
            return True
        
        return False
        
    except Exception as e:
        logger.warning(f"Cache feedback update failed: {e}")
        return False


def invalidate_cache_entry(question: str) -> bool:
    """
    Manually invalidate a cache entry.
    
    Args:
        question: The question to invalidate
        
    Returns:
        True if invalidated
    """
    try:
        from ..models import SemanticCache
        
        question_hash = SemanticCache.create_hash(question)
        updated = SemanticCache.objects.filter(question_hash=question_hash).update(is_valid=False)
        
        if updated:
            logger.info(f"💾 Cache entry INVALIDATED")
            return True
        
        return False
        
    except Exception as e:
        logger.warning(f"Cache invalidation failed: {e}")
        return False


def get_cache_stats() -> dict:
    """
    Get cache statistics for monitoring.
    
    Returns:
        Dictionary with cache stats
    """
    try:
        from ..models import SemanticCache
        from django.db.models import Sum, Avg
        
        total = SemanticCache.objects.count()
        valid = SemanticCache.objects.filter(is_valid=True).count()
        
        agg = SemanticCache.objects.aggregate(
            total_hits=Sum('hit_count'),
            avg_quality=Avg('quality_score'),
            total_positive=Sum('positive_feedback'),
            total_negative=Sum('negative_feedback')
        )
        
        return {
            "total_entries": total,
            "valid_entries": valid,
            "invalid_entries": total - valid,
            "total_hits": agg['total_hits'] or 0,
            "avg_quality": round(agg['avg_quality'] or 0, 2),
            "total_positive_feedback": agg['total_positive'] or 0,
            "total_negative_feedback": agg['total_negative'] or 0
        }
        
    except Exception as e:
        logger.warning(f"Cache stats failed: {e}")
        return {"error": str(e)}
