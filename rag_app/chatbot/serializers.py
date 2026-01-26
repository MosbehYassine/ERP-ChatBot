from rest_framework import serializers
from .models import Conversation, Message, RetrievedChunk, MessageFeedback

class RetrievedChunkSerializer(serializers.ModelSerializer):
    class Meta:
        model = RetrievedChunk
        fields = ["titre", "texte", "source_file", "score", "raw_meta"]


class MessageFeedbackSerializer(serializers.ModelSerializer):
    """Serializer for message feedback (Human-in-the-Loop)"""
    class Meta:
        model = MessageFeedback
        fields = ["id", "feedback_type", "comment", "created_at"]


class MessageSerializer(serializers.ModelSerializer):
    retrieved_chunks = RetrievedChunkSerializer(many=True, read_only=True)
    feedback = MessageFeedbackSerializer(read_only=True)  # Include feedback status in response
    reasoning = serializers.SerializerMethodField()  # Extract reasoning from generation_info

    class Meta:
        model = Message
        fields = ["id", "role", "content", "created_at", "retrieved_chunks", "generation_info", "feedback", "reasoning"]
    
    def get_reasoning(self, obj):
        """Extract reasoning from generation_info for Chain of Thought display."""
        if obj.generation_info and isinstance(obj.generation_info, dict):
            return obj.generation_info.get("reasoning", "")
        return ""


class ConversationListSerializer(serializers.ModelSerializer):
    """Serializer pour la liste des conversations (sidebar)"""
    class Meta:
        model = Conversation
        fields = ["id", "title", "created_at", "updated_at"]


class ConversationDetailSerializer(serializers.ModelSerializer):
    """Serializer pour une conversation avec tous ses messages"""
    messages = MessageSerializer(many=True, read_only=True)

    class Meta:
        model = Conversation
        fields = ["id", "title", "created_at", "updated_at", "messages"]
