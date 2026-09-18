"""Shared enums and small value types."""

from __future__ import annotations

from enum import Enum


class Action(str, Enum):
    ACT = "act"
    VERIFY = "verify"
    ASK = "ask"
    DELEGATE = "delegate"


class Domain(str, Enum):
    FILES = "files"
    EMAIL = "email"
    SEARCH = "search"
    FINANCE = "finance"
    LEGAL = "legal"
    HR = "hr"
    KNOWLEDGE = "knowledge"
    SCHEDULING = "scheduling"
    WEB = "web"
