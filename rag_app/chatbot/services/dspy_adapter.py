"""
DSPy Adapter for llama-cpp
Provides a custom LM class to connect DSPy with our local Llama model.
"""
import dspy
import logging

logger = logging.getLogger(__name__)


class LlamaCppLM(dspy.LM):
    """
    DSPy Language Model adapter for llama-cpp.
    This allows DSPy modules like ChainOfThought to use our local Llama model.
    """
    
    def __init__(self, max_tokens: int = 800):
        """
        Initialize the LlamaCpp adapter.
        
        Args:
            max_tokens: Maximum tokens for generation
        """
        self.max_tokens = max_tokens
        self.history = []
        super().__init__(model="llama-cpp-local")
    
    def __call__(self, prompt: str = None, messages: list = None, **kwargs) -> list:
        """
        Generate response using llama-cpp.
        
        Args:
            prompt: Direct prompt string
            messages: List of message dicts (for chat format)
            **kwargs: Additional generation parameters
            
        Returns:
            List containing the generated response
        """
        # Import here to avoid circular imports
        from .rag import generate_with_llamacpp
        
        # Handle both prompt and messages format
        if messages:
            # Convert messages to a single prompt
            prompt_parts = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    prompt_parts.append(f"[System]: {content}")
                elif role == "user":
                    prompt_parts.append(f"[User]: {content}")
                elif role == "assistant":
                    prompt_parts.append(f"[Assistant]: {content}")
            prompt = "\n".join(prompt_parts)
        
        if not prompt:
            logger.warning("LlamaCppLM called without prompt or messages")
            return [""]
        
        try:
            # Get max_tokens from kwargs or use default
            max_tokens = kwargs.get("max_tokens", self.max_tokens)
            
            # Generate response
            response = generate_with_llamacpp(prompt, max_tokens=max_tokens)
            
            logger.info(f"🧠 DSPy LlamaCpp generated {len(response)} chars")
            
            # Track history for debugging
            self.history.append({
                "prompt": prompt[:200] + "..." if len(prompt) > 200 else prompt,
                "response": response[:200] + "..." if len(response) > 200 else response
            })
            
            return [response]
            
        except Exception as e:
            logger.error(f"LlamaCppLM generation error: {e}")
            return [f"Erreur de génération: {str(e)}"]


def get_dspy_lm(max_tokens: int = 800) -> LlamaCppLM:
    """Factory function to get a configured DSPy LM instance."""
    return LlamaCppLM(max_tokens=max_tokens)
