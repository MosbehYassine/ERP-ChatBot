from rest_framework.views import APIView
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework import status
from django.shortcuts import get_object_or_404
from django.db import transaction
from .services.title_generator import generate_conversation_title

from .models import Conversation, Message, RetrievedChunk
from .serializers import (
    ConversationListSerializer,
    ConversationDetailSerializer,
    MessageSerializer
)
from .services.rag import rag_pipeline
from datetime import timedelta
from django.utils import timezone

# Endpoint pour poser une question (existant)
class AskRagAPIView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, *args, **kwargs):
        question = request.data.get("question")
        conv_id = request.data.get("conversation_id")
        if not question:
            return Response({"detail": "champ 'question' requis"}, status=status.HTTP_400_BAD_REQUEST)

        user = request.user
        if conv_id:
            conv = get_object_or_404(Conversation, id=conv_id, user=user)
        else:
            conv = Conversation.objects.create(user=user, title=question[:120])

        with transaction.atomic():
            user_msg = Message.objects.create(conversation=conv, role="user", content=question)
            response_text, retrieved_chunks, timings = rag_pipeline(question)

            assistant_msg = Message.objects.create(
                conversation=conv, role="assistant", content=response_text,
                generation_info={"timings": timings}
            )

            for rc in retrieved_chunks:
                RetrievedChunk.objects.create(
                    message=assistant_msg,
                    titre=rc.get("titre") or rc.get("title", ""),
                    texte=rc.get("texte") or rc.get("text", ""),
                    source_file=rc.get("file") or rc.get("source", ""),
                    score=rc.get("_score") or rc.get("score"),
                    raw_meta={k: v for k, v in rc.items() if k not in ["titre", "texte", "file", "_score"]}
                )

        return Response({
    "conversation_id": conv.id,
    "response": response_text,
    "timings": timings,
    "retrieved_chunks": [
        {
            "titre": rc.get("titre") or rc.get("title", ""),
            "texte": rc.get("texte") or rc.get("text", ""),
            "source_file": rc.get("file") or rc.get("source", ""),
            "score": rc.get("_score") or rc.get("score"),
            "raw_meta": {k: v for k, v in rc.items() if k not in ["titre", "texte", "file", "_score"]}
        }
        for rc in retrieved_chunks
    ]
})


# Liste toutes les conversations
class ConversationListAPIView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        conversations = Conversation.objects.filter(user=request.user).order_by("-updated_at")
        serializer = ConversationListSerializer(conversations, many=True)
        return Response(serializer.data)


# Créer une nouvelle conversation
class ConversationCreateAPIView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        title = request.data.get("title", "Nouvelle conversation")
        conversation = Conversation.objects.create(user=request.user, title=title)
        serializer = ConversationListSerializer(conversation)
        return Response(serializer.data, status=status.HTTP_201_CREATED)


# Lister tous les messages d'une conversation
class MessageListAPIView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, conversation_id):
        conversation = get_object_or_404(Conversation, id=conversation_id, user=request.user)
        serializer = MessageSerializer(conversation.messages.all(), many=True)
        return Response(serializer.data)


# Ajouter un message à une conversation
class MessageCreateAPIView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, conversation_id):
        conversation = get_object_or_404(Conversation, id=conversation_id, user=request.user)
        role = request.data.get("role", "user")
        content = request.data.get("content")

        if not content:
            return Response({"error": "Le contenu est requis"}, status=status.HTTP_400_BAD_REQUEST)

        message = Message.objects.create(conversation=conversation, role=role, content=content)
        serializer = MessageSerializer(message)
        return Response(serializer.data, status=status.HTTP_201_CREATED)

class ConversationCleanupAPIView(APIView):
    permission_classes = [IsAuthenticated]

    def delete(self, request):
        """Supprime toutes les conversations sans messages"""
        five_minutes_ago = timezone.now() - timedelta(seconds=5)
        conversations = Conversation.objects.filter(
            user=request.user,
            messages__isnull=True,
            created_at__lte=five_minutes_ago
            )
        count = conversations.count()
        conversations.delete()
        return Response({"detail": f"{count} conversations supprimées."}, status=status.HTTP_200_OK)
    
class ConversationTitleAPIView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, conversation_id):
        """
        Génère un titre pour une conversation en se basant sur les deux premiers messages.
        """
        conversation = get_object_or_404(Conversation, id=conversation_id, user=request.user)

        # Si la conversation a déjà un titre, on ne le régénère pas
        if conversation.title and conversation.title.strip() != "":
            return Response({"detail": "Titre déjà défini."}, status=status.HTTP_200_OK)

        # Récupérer les deux premiers messages
        messages = conversation.messages.order_by("created_at")[:2]
        if not messages.exists():
            return Response({"detail": "Pas assez de messages pour générer un titre."},
                            status=status.HTTP_400_BAD_REQUEST)

        # Formatage pour le modèle
        msg_list = [{"role": m.role, "content": m.content} for m in messages]

        # Génération via LLM
        title = generate_conversation_title(msg_list)

        # Sauvegarde
        conversation.title = title
        conversation.save(update_fields=["title", "updated_at"])

        return Response({"conversation_id": conversation.id, "title": title}, status=status.HTTP_200_OK)