from django.urls import path
from .views import (
    AskRagAPIView,
    ConversationListAPIView,
    ConversationCreateAPIView,
    MessageListAPIView,
    MessageCreateAPIView,
    ConversationCleanupAPIView,
    ConversationTitleAPIView,
    MessageFeedbackAPIView
    )

urlpatterns = [
    path("ask/", AskRagAPIView.as_view(), name="rag-ask"),
    path("conversations/", ConversationListAPIView.as_view(), name="conversation-list"),
    path("conversations/create/", ConversationCreateAPIView.as_view(), name="conversation-create"),
    path("conversations/cleanup/", ConversationCleanupAPIView.as_view(), name="conversation-cleanup"),
    path("conversations/<int:conversation_id>/messages/", MessageListAPIView.as_view(), name="message-list"),
    path("conversations/<int:conversation_id>/messages/create/", MessageCreateAPIView.as_view(), name="message-create"),
    path("conversations/<int:conversation_id>/generate-title/", ConversationTitleAPIView.as_view(), name="conversation-generate-title"),
    # Human-in-the-Loop feedback endpoint
    path("messages/<int:message_id>/feedback/", MessageFeedbackAPIView.as_view(), name="message-feedback"),
]
