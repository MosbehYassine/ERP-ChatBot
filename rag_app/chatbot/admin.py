from django.contrib import admin
from .models import Conversation, Message, RetrievedChunk, ConversationSummary

@admin.register(Conversation)
class ConversationAdmin(admin.ModelAdmin):
    list_display = ("id","user","title","created_at")

@admin.register(Message)
class MessageAdmin(admin.ModelAdmin):
    list_display = ("id","conversation","role","created_at")

@admin.register(RetrievedChunk)
class RetrievedChunkAdmin(admin.ModelAdmin):
    list_display = ("id","titre","source_file","score")

@admin.register(ConversationSummary)
class ConversationSummaryAdmin(admin.ModelAdmin):
    """Admin for managing conversation summaries - useful for debugging memory system."""
    list_display = ("id", "conversation", "messages_summarized", "message_range_start", "message_range_end", "created_at")
    list_filter = ("created_at",)
    search_fields = ("summary_text",)
    readonly_fields = ("summary_text", "message_range_start", "message_range_end", "messages_summarized", "created_at")
    ordering = ("-created_at",)
