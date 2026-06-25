"""Consumers: render an AgentEvent stream into a concrete UI.

    from src.ui import ChainlitTurnRenderer
"""

from src.ui.renderer import (
    ASSISTANT,
    ChainlitTurnRenderer,
    build_chat_profiles,
    ensure_files_dir,
    session_stats_element,
    settings_panel,
    usage_card_props,
)

__all__ = [
    "ASSISTANT",
    "ChainlitTurnRenderer",
    "build_chat_profiles",
    "ensure_files_dir",
    "session_stats_element",
    "settings_panel",
    "usage_card_props",
]
