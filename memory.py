"""
Conversation memory management.
"""

from typing import List, Dict, Tuple
import config


class ConversationMemory:
    """Manages conversation history for multi-turn dialogues."""
    
    def __init__(self, max_messages: int = None):
        """
        Initialize conversation memory.
        
        Args:
            max_messages: Maximum number of messages to keep in history
        """
        self.max_messages = max_messages or config.MAX_HISTORY_MESSAGES
        self.history: List[Tuple[str, str]] = []  # List of (user, assistant) pairs
    
    def add_exchange(self, user_message: str, assistant_message: str):
        """
        Add a user-assistant exchange to history.
        
        Args:
            user_message: User's message
            assistant_message: Assistant's response
        """
        self.history.append((user_message, assistant_message))
        
        # Trim history if it exceeds max_messages
        if len(self.history) > self.max_messages:
            self.history = self.history[-self.max_messages:]
    
    def get_history(self) -> List[Tuple[str, str]]:
        """
        Get conversation history.
        
        Returns:
            List of (user, assistant) message pairs
        """
        return self.history.copy()
    
    def format_history(self) -> str:
        """
        Format history as a string for prompt injection.
        
        Returns:
            Formatted history string
        """
        if not self.history:
            return "No previous conversation."
        
        formatted = []
        for user_msg, assistant_msg in self.history:
            formatted.append(f"User: {user_msg}")
            formatted.append(f"Assistant: {assistant_msg}")
        
        return "\n".join(formatted)
    
    def clear(self):
        """Clear conversation history."""
        self.history = []
    
    def get_recent(self, n: int = None) -> List[Tuple[str, str]]:
        """
        Get the most recent N exchanges.
        
        Args:
            n: Number of recent exchanges to return
            
        Returns:
            List of recent (user, assistant) pairs
        """
        if n is None:
            n = self.max_messages
        
        return self.history[-n:] if len(self.history) > n else self.history


if __name__ == "__main__":
    # Test conversation memory
    memory = ConversationMemory(max_messages=3)
    
    memory.add_exchange("What is PTO?", "PTO is Paid Time Off.")
    memory.add_exchange("How many days?", "15 days per year for 0-2 years.")
    memory.add_exchange("Can I carry over?", "Yes, up to 5 days.")
    
    print("Full history:")
    print(memory.format_history())
    
    print(f"\nHistory length: {len(memory.get_history())}")
    
    memory.clear()
    print(f"\nAfter clear: {len(memory.get_history())}")

