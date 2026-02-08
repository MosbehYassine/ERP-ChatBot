"""
Conversation Summarization Service
Generates concise summaries of message batches for long-term memory.

This service implements a sliding window + progressive summarization strategy:
- Every 10 messages, create a concise summary via LLM
- Each summary incorporates the previous one for "infinite memory" effect
- LLM receives: [Previous Summary] + [Last 10 Messages] for context
"""
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# Configuration
SUMMARY_BATCH_SIZE = 10  # Number of messages before creating a summary
MAX_SUMMARY_LENGTH = 300  # Max characters for summary content
MAX_MESSAGE_PREVIEW = 300  # Max characters per message in transcript


def generate_summary(messages: List[Dict], previous_summary: Optional[str] = None) -> str:
    """
    Generate a summary of conversation messages using the LLM.
    
    This creates a concise French summary that captures:
    - Main topics discussed
    - Key questions from the user
    - Important information provided by the assistant
    - Context needed for future questions
    
    Args:
        messages: List of {"role": "user"|"assistant", "content": "..."}
        previous_summary: Optional previous summary to incorporate
    
    Returns:
        A concise summary string in French
    """
    from .rag import generate_with_llamacpp
    
    # Build message transcript with truncation for long messages
    transcript_lines = []
    for msg in messages:
        role = "Utilisateur" if msg["role"] == "user" else "Assistant"
        content = msg["content"]
        if len(content) > MAX_MESSAGE_PREVIEW:
            content = content[:MAX_MESSAGE_PREVIEW] + "..."
        transcript_lines.append(f"{role}: {content}")
    
    transcript = "\n".join(transcript_lines)
    
    # Build context section if we have a previous summary
    context_section = ""
    if previous_summary:
        context_section = f"""**Résumé précédent de la conversation**:
{previous_summary[:MAX_SUMMARY_LENGTH]}

"""
    
    prompt = f"""{context_section}**Échange récent à résumer**:
{transcript}

**Instruction**: Génère un résumé CONCIS (maximum 150 mots) en français qui capture:
1. Les sujets principaux discutés (logiciel Divalto, modules spécifiques, etc.)
2. Les questions clés posées par l'utilisateur
3. Les informations importantes fournies par l'assistant
4. Le contexte nécessaire pour comprendre les futures questions

IMPORTANT: Le résumé doit permettre de comprendre les références comme "il", "le", "ça" dans les prochaines questions.

**Résumé**:"""
    
    try:
        summary = generate_with_llamacpp(prompt, max_tokens=200)
        logger.info(f"✅ Generated summary: {len(summary)} chars for {len(messages)} messages")
        return summary.strip()
    except Exception as e:
        logger.error(f"Failed to generate summary: {e}")
        # Fallback: create a basic topic-based summary from user questions
        topics = []
        for msg in messages:
            if msg["role"] == "user":
                # Take first 50 chars of each user message as topic
                topic = msg["content"][:50].strip()
                if topic and topic not in topics:
                    topics.append(topic)
        return f"Sujets abordés: {', '.join(topics[:3])}" if topics else "Échange général sur Divalto"


def should_create_summary(conversation, message_count: int = None) -> bool:
    """
    Determine if we should create a new summary based on message count.
    
    A summary is created when there are 10+ unsummarized messages.
    
    Args:
        conversation: The Conversation model instance
        message_count: Optional pre-computed message count
    
    Returns:
        True if a new summary should be created
    """
    # Get the most recent summary (if any)
    last_summary = conversation.summaries.first()  # Ordered by -created_at
    
    if last_summary:
        # Count messages created after the last summarized message
        unsummarized_count = conversation.messages.filter(
            id__gt=last_summary.message_range_end
        ).count()
    else:
        # No summaries yet, count all messages
        unsummarized_count = conversation.messages.count()
    
    return unsummarized_count >= SUMMARY_BATCH_SIZE


def create_and_store_summary(conversation) -> Optional[str]:
    """
    Create a new summary for the conversation and store it in the database.
    
    This function:
    1. Gets the last 10 unsummarized messages
    2. Generates a summary via LLM (incorporating any previous summary)
    3. Stores the summary in ConversationSummary model
    
    Args:
        conversation: The Conversation model instance
    
    Returns:
        The generated summary text, or None if not enough messages
    """
    from chatbot.models import ConversationSummary
    
    # Get the last summary (if any)
    last_summary = conversation.summaries.first()  # Most recent by ordering
    previous_summary_text = last_summary.summary_text if last_summary else None
    
    # Get messages to summarize (the next batch of 10)
    if last_summary:
        messages_to_summarize = conversation.messages.filter(
            id__gt=last_summary.message_range_end
        ).order_by('created_at')[:SUMMARY_BATCH_SIZE]
    else:
        messages_to_summarize = conversation.messages.order_by('created_at')[:SUMMARY_BATCH_SIZE]
    
    messages_list = list(messages_to_summarize)
    
    if len(messages_list) < SUMMARY_BATCH_SIZE:
        logger.debug(f"Not enough messages to summarize: {len(messages_list)} < {SUMMARY_BATCH_SIZE}")
        return None
    
    # Convert to list format for summarization
    messages_data = [
        {"role": msg.role, "content": msg.content}
        for msg in messages_list
    ]
    
    # Generate summary with LLM
    summary_text = generate_summary(messages_data, previous_summary_text)
    
    # Chain summaries: incorporate previous summary context
    if previous_summary_text:
        # Create a chained summary that references the previous context
        chained_summary = f"{summary_text}"
        # Keep it concise - no need to repeat the full previous summary
    else:
        chained_summary = summary_text
    
    # Get message ID range
    message_ids = [msg.id for msg in messages_list]
    
    # Store the summary in database
    try:
        new_summary = ConversationSummary.objects.create(
            conversation=conversation,
            summary_text=chained_summary,
            messages_summarized=len(message_ids),
            message_range_start=min(message_ids),
            message_range_end=max(message_ids)
        )
        
        logger.info(
            f"📝 Created summary #{new_summary.id} for conversation #{conversation.id} "
            f"(messages {min(message_ids)}-{max(message_ids)})"
        )
        return chained_summary
        
    except Exception as e:
        logger.error(f"Failed to store summary: {e}")
        return None


def get_conversation_context(conversation) -> tuple:
    """
    Build the full conversation context for the LLM.
    
    Returns both the summary (for long-term context) and recent messages
    (for immediate context).
    
    Args:
        conversation: The Conversation model instance
    
    Returns:
        tuple: (summary_text or None, list of recent message dicts)
    """
    # Get the latest summary
    latest_summary = conversation.summaries.first()
    summary_text = latest_summary.summary_text if latest_summary else None
    
    # Get recent messages (last 10)
    recent_messages = conversation.messages.order_by('-created_at')[:10]
    messages_list = [
        {"role": msg.role, "content": msg.content}
        for msg in reversed(recent_messages)  # Oldest first for chronological order
    ]
    
    return summary_text, messages_list
