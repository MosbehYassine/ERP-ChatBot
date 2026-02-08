from django.conf import settings
from django.db import models

User = settings.AUTH_USER_MODEL

class Conversation(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="conversations")
    title = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    metadata = models.JSONField(blank=True, null=True)

    def __str__(self):
        return f"Conversation #{self.id} - {self.user}"

class Message(models.Model):
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="messages")
    role = models.CharField(max_length=20, choices=[("user","user"),("assistant","assistant"),("system","system")])
    content = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    tokens_estimate = models.IntegerField(null=True, blank=True)
    generation_info = models.JSONField(null=True, blank=True)

    def __str__(self):
        return f"[{self.role}] {self.content[:50]}"

class RetrievedChunk(models.Model):
    message = models.ForeignKey(Message, on_delete=models.CASCADE, related_name="retrieved_chunks")
    titre = models.CharField(max_length=512)
    texte = models.TextField()
    source_file = models.CharField(max_length=1024, blank=True, null=True)
    score = models.FloatField(null=True, blank=True)
    raw_meta = models.JSONField(null=True, blank=True)

    def __str__(self):
        return self.titre[:80]


class ConversationSummary(models.Model):
    """
    Stores periodic summaries of conversation messages.
    Used for efficient long-term context memory.
    
    Every 10 messages, the system generates a concise summary to maintain
    context without overwhelming the LLM with full message history.
    """
    conversation = models.ForeignKey(
        Conversation, 
        on_delete=models.CASCADE, 
        related_name="summaries"
    )
    summary_text = models.TextField()  # The LLM-generated summary
    messages_summarized = models.IntegerField()  # Number of messages this summary covers
    message_range_start = models.IntegerField()  # First message ID in this summary
    message_range_end = models.IntegerField()  # Last message ID in this summary
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
        verbose_name = "Conversation Summary"
        verbose_name_plural = "Conversation Summaries"
    
    def __str__(self):
        return f"Summary for Conv #{self.conversation_id} ({self.messages_summarized} msgs)"


class MessageFeedback(models.Model):
    """
    Stores user feedback on assistant messages.
    Used for Human-in-the-Loop learning to improve responses over time.
    """
    FEEDBACK_CHOICES = [
        ('positive', 'Positive'),  # 👍
        ('negative', 'Negative'),  # 👎
    ]
    
    message = models.OneToOneField(
        Message, 
        on_delete=models.CASCADE, 
        related_name='feedback'
    )
    feedback_type = models.CharField(max_length=10, choices=FEEDBACK_CHOICES)
    comment = models.TextField(blank=True, null=True)  # Optional user comment for detailed feedback
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        verbose_name = "Message Feedback"
        verbose_name_plural = "Message Feedbacks"
    
    def __str__(self):
        return f"{self.feedback_type} on Message #{self.message_id}"


class SemanticCache(models.Model):
    """
    Semantic caching for Q&A pairs.
    Reduces redundant LLM calls for similar questions.
    
    Feature I: When a new question is semantically similar (>92%) to a cached one,
    the cached answer is returned instead of running the full pipeline.
    """
    question = models.TextField(db_index=True)
    question_hash = models.CharField(max_length=64, db_index=True)  # SHA256 for quick lookup
    question_embedding = models.BinaryField(null=True, blank=True)  # Serialized numpy array
    
    answer = models.TextField()
    thinking_trace = models.TextField(blank=True, null=True)  # Optional reasoning trace
    
    # Quality metrics
    quality_score = models.FloatField(default=0.0)  # From self-critique
    confidence_score = models.FloatField(default=0.0)
    hit_count = models.IntegerField(default=0)  # How many times this cache was used
    
    # Feedback
    positive_feedback = models.IntegerField(default=0)
    negative_feedback = models.IntegerField(default=0)
    
    # Metadata
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_valid = models.BooleanField(default=True)  # Can be invalidated if knowledge changes
    
    class Meta:
        verbose_name = "Semantic Cache Entry"
        verbose_name_plural = "Semantic Cache Entries"
        ordering = ['-hit_count', '-quality_score']
    
    def __str__(self):
        return f"Cache: {self.question[:50]}... (hits: {self.hit_count})"
    
    def increment_hit(self):
        """Increment the hit count for this cache entry."""
        self.hit_count += 1
        self.save(update_fields=['hit_count'])
    
    def add_feedback(self, is_positive: bool):
        """Update feedback counts."""
        if is_positive:
            self.positive_feedback += 1
        else:
            self.negative_feedback += 1
            # If too much negative feedback, invalidate
            if self.negative_feedback >= 3 and self.negative_feedback > self.positive_feedback:
                self.is_valid = False
        self.save()
    
    @classmethod
    def create_hash(cls, question: str) -> str:
        """Create a hash for quick lookup."""
        import hashlib
        normalized = question.lower().strip()
        return hashlib.sha256(normalized.encode()).hexdigest()


class ReasoningTrace(models.Model):
    """
    Stores detailed reasoning traces for debugging and analysis.
    Links to messages to provide explainability.
    """
    message = models.OneToOneField(
        Message,
        on_delete=models.CASCADE,
        related_name='reasoning_trace'
    )
    
    # Step-by-step trace
    understanding_json = models.JSONField(null=True, blank=True)  # Step 1 output
    plan_json = models.JSONField(null=True, blank=True)  # Step 2 output
    retrieval_json = models.JSONField(null=True, blank=True)  # Step 3-4 output
    thinking_json = models.JSONField(null=True, blank=True)  # Step 5 output
    critique_json = models.JSONField(null=True, blank=True)  # Step 7 output
    verification_json = models.JSONField(null=True, blank=True)  # Step 9 output
    
    # Metrics
    processing_time = models.FloatField(null=True, blank=True)  # Seconds
    llm_calls = models.IntegerField(default=0)
    refinement_iterations = models.IntegerField(default=0)
    
    # Sources
    used_glossary = models.BooleanField(default=False)
    used_web_search = models.BooleanField(default=False)
    sources = models.JSONField(null=True, blank=True)  # List of source citations
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        verbose_name = "Reasoning Trace"
        verbose_name_plural = "Reasoning Traces"
    
    def __str__(self):
        return f"Trace for Message #{self.message_id}"
