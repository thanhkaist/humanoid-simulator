"""Composable named reward terms and the RewardManager that combines them.

CLAUDE.md: "A single monolithic reward function is not acceptable." Every
term is a free function grouped by theme (tracking.py, regularizers.py,
contact.py) so tasks compose from a shared library instead of copy-pasting.
"""

from rewards.base import RewardTerm
from rewards.manager import RewardManager

__all__ = ["RewardManager", "RewardTerm"]
