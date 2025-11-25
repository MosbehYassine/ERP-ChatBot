from django.contrib import admin
from .models import Conversation, Message, RetrievedChunk

@admin.register(Conversation)
class ConversationAdmin(admin.ModelAdmin):
    list_display = ("id","user","title","created_at")

@admin.register(Message)
class MessageAdmin(admin.ModelAdmin):
    list_display = ("id","conversation","role","created_at")

@admin.register(RetrievedChunk)
class RetrievedChunkAdmin(admin.ModelAdmin):
    list_display = ("id","titre","source_file","score")
