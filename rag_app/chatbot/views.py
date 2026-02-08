from rest_framework.views import APIView
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework import status
from django.shortcuts import get_object_or_404
from django.db import transaction
from .services.title_generator import generate_conversation_title

from .models import Conversation, Message, RetrievedChunk, MessageFeedback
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
            # ═══════════════════════════════════════════════════════════════
            # IMPROVED SESSION MEMORY: Sliding Window + Progressive Summarization
            # - Always includes last 10 messages (instead of 6)
            # - Creates summaries every 10 messages for long-term context
            # - Uses chained summaries for "infinite memory" effect
            # ═══════════════════════════════════════════════════════════════
            from .services.summarization_service import (
                should_create_summary, 
                create_and_store_summary,
            )
            
            conversation_history = []
            conversation_summary = None
            
            if conv_id:  # Only for existing conversations
                # 1. Check if we need to create a new summary (every 10 messages)
                if should_create_summary(conv):
                    create_and_store_summary(conv)
                
                # 2. Get the latest summary for long-term context
                latest_summary = conv.summaries.first()  # Ordered by -created_at
                if latest_summary:
                    conversation_summary = latest_summary.summary_text
                
                # 3. Get recent messages (last 10 instead of 6)
                recent_messages = conv.messages.order_by('-created_at')[:10]
                conversation_history = [
                    {"role": msg.role, "content": msg.content}
                    for msg in reversed(recent_messages)  # Oldest first for chronological order
                ]
            
            user_msg = Message.objects.create(conversation=conv, role="user", content=question)
            
            # Pass conversation history AND summary to RAG pipeline for full context memory
            # Now returns 4 values: response, chunks, timings, reasoning (Chain of Thought)
            response_text, retrieved_chunks, timings, reasoning = rag_pipeline(
                question, 
                conversation_history=conversation_history,
                conversation_summary=conversation_summary  # NEW: pass summary for long-term context
            )

            assistant_msg = Message.objects.create(
                conversation=conv, role="assistant", content=response_text,
                generation_info={"timings": timings, "reasoning": reasoning}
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
    "message_id": assistant_msg.id,  # Added for Human-in-the-Loop feedback
    "response": response_text,
    "reasoning": reasoning,  # Chain of Thought reasoning steps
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


class MessageFeedbackAPIView(APIView):
    """
    Submit feedback (👍/👎) for a bot message.
    Used for Human-in-the-Loop learning to improve responses over time.
    """
    permission_classes = [IsAuthenticated]

    def post(self, request, message_id):
        # Only allow feedback on assistant messages that belong to the user
        message = get_object_or_404(
            Message, 
            id=message_id, 
            conversation__user=request.user,
            role='assistant'
        )
        
        feedback_type = request.data.get('feedback_type')
        if feedback_type not in ['positive', 'negative']:
            return Response(
                {"detail": "feedback_type must be 'positive' or 'negative'"}, 
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Create or update feedback (one feedback per message)
        feedback, created = MessageFeedback.objects.update_or_create(
            message=message,
            defaults={
                'feedback_type': feedback_type,
                'comment': request.data.get('comment', '')
            }
        )
        
        # FEATURE I: Update Semantic Cache based on feedback
        # Find the user question that prompted this answer
        try:
            previous_msg = Message.objects.filter(
                conversation=message.conversation,
                id__lt=message.id,
                role='user'
            ).order_by('-id').first()
            
            if previous_msg:
                from .services.semantic_cache_service import update_cache_feedback
                is_positive = (feedback_type == 'positive')
                updated = update_cache_feedback(previous_msg.content, is_positive)
                if updated:
                    print(f"Cache updated for question: {previous_msg.content[:30]}...")
        except Exception as e:
            print(f"Failed to update cache feedback: {e}")
        
        return Response({
            "message_id": message_id,
            "feedback_type": feedback_type,
            "created": created
        }, status=status.HTTP_201_CREATED if created else status.HTTP_200_OK)