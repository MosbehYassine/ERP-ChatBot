from rest_framework import serializers
from .models import Conversation, Message, RetrievedChunk

class RetrievedChunkSerializer(serializers.ModelSerializer):
    class Meta:
        model = RetrievedChunk
        fields = ["titre", "texte", "source_file", "score", "raw_meta"]

class MessageSerializer(serializers.ModelSerializer):
    retrieved_chunks = RetrievedChunkSerializer(many=True, read_only=True)

    class Meta:
        model = Message
        fields = ["id", "role", "content", "created_at", "retrieved_chunks", "generation_info"]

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
