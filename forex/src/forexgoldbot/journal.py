"""Persistent trade journal (JSONL format)."""
import json
import os
from typing import List, Dict


class TradeJournal:
    """
    Persistent trade logging using JSON Lines (JSONL) format.
    
    Each line in the journal file is a single JSON object representing
    one completed trade with all relevant details.
    """
    
    def __init__(self, path: str):
        """
        Initialize trade journal.
        
        Args:
            path: File path for the journal (directory will be created if needed)
        """
        self.path = path
        
        # Ensure directory exists
        dir_path = os.path.dirname(path)
        if dir_path:  # Only create dir if there's a dirname
            os.makedirs(dir_path, exist_ok=True)

    def record(self, trade: Dict) -> None:
        """
        Record a completed trade to the journal.
        
        Args:
            trade: Dictionary containing trade details including:
                   id, symbol, side, units, entry_price, exit_price,
                   stop_loss, take_profit, pnl, open_time, close_time,
                   close_reason
        """
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(trade, default=str) + "\n")

    def load(self) -> List[Dict]:
        """
        Load all trades from the journal.
        
        Returns:
            List of trade dictionaries, or empty list if file doesn't exist
        """
        if not os.path.exists(self.path):
            return []
            
        out = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:  # Skip empty lines
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        # Skip malformed JSON lines
                        continue
        return out

    def clear(self) -> None:
        """Clear all records from the journal."""
        with open(self.path, "w", encoding="utf-8") as f:
            pass  # Truncate file