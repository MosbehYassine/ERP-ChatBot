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
