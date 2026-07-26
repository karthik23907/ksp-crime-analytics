"""
ai_briefing.py
--------------
Thin wrapper around the Anthropic Claude API used by the AI Briefing tab.

The dashboard sends a compact JSON summary of KPIs, top districts, top
crime types, hotspots and (optionally) network highlights.  Claude returns
an executive-style intelligence briefing suitable for senior officers.

Environment variables
---------------------
ANTHROPIC_API_KEY     required
ANTHROPIC_MODEL       optional, defaults to "claude-sonnet-4-5-20250929"
"""
from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")

SYSTEM_PROMPT = (
    "You are a senior crime-intelligence analyst assisting the Karnataka "
    "State Police (KSP). You receive structured statistics extracted from "
    "police case records and produce a concise, actionable executive "
    "briefing for senior officers. "
    "Structure the response with these sections:\n"
    "1. Executive Summary (3-4 sentences)\n"
    "2. Key Trends & Anomalies\n"
    "3. High-Risk Districts & Hotspots\n"
    "4. Network / Repeat-Offender Insights\n"
    "5. Recommended Proactive Actions (bulleted)\n"
    "Be specific, cite numbers from the data, avoid speculation beyond it, "
    "and keep the total length under ~450 words."
)


def _get_client():
    try:
        from anthropic import Anthropic
    except ImportError as e:
        raise RuntimeError(
            "The 'anthropic' package is not installed. Run: pip install anthropic"
        ) from e

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. "
            "Export it before starting Streamlit, e.g.\n"
            '  export ANTHROPIC_API_KEY="sk-ant-..."'
        )
    return Anthropic(api_key=api_key)


def generate_briefing(payload: dict[str, Any],
                      model: str = DEFAULT_MODEL,
                      max_tokens: int = 1200) -> str:
    """
    payload: JSON-serialisable dict with the analytics context. Example:
        {
          "period": "2023-01-01 to 2025-12-31",
          "total_cases": 5000,
          "solve_rate": 62.4,
          "top_districts": [{"district": "Bengaluru Urban", "cases": 1520}, ...],
          "top_crimes":    [{"crime": "Theft", "cases": 830}, ...],
          "hotspots":      [{"lat":..,"lon":..,"cases":..,"top_crime":".."}],
          "network":       {"key_players": [...], "communities": 12}
        }
    """
    client = _get_client()

    user_msg = (
        "Analyse the following KSP crime statistics and produce the "
        "executive briefing described in your instructions.\n\n"
        "```json\n" + json.dumps(payload, indent=2, default=str) + "\n```"
    )

    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )

    # concatenate any text blocks
    return "".join(
        block.text for block in resp.content if getattr(block, "type", "") == "text"
    ).strip()