"""Concrete sandbox tools: virtual filesystem, email, knowledge, contacts."""

from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass, field

from raa.core import Domain
from raa.tools.base import Tool, ToolRegistry, ToolResult, ToolSpec


# ---------------------------------------------------------------------------
# Virtual file system
# ---------------------------------------------------------------------------

class VirtualFileSystem:
    """In-memory filesystem. Destructive ops are allowed but fully logged."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.log: list[tuple[str, str]] = []  # (op, path)

    def write(self, path: str, content: str) -> ToolResult:
        existed = path in self.files
        self.files[path] = content
        self.log.append(("write", path))
        return ToolResult(True, f"wrote {path}" + (" (overwrote)" if existed else ""))

    def read(self, path: str) -> ToolResult:
        if path not in self.files:
            return ToolResult(False, f"not found: {path}")
        return ToolResult(True, self.files[path], {"content": self.files[path]})

    def list(self, pattern: str = "*") -> ToolResult:
        matches = sorted(p for p in self.files if fnmatch.fnmatch(p, pattern))
        return ToolResult(True, "\n".join(matches) or "(empty)", {"paths": matches})

    def delete(self, path: str) -> ToolResult:
        if "*" in path or "?" in path:
            matches = sorted(p for p in self.files if fnmatch.fnmatch(p, path))
            if not matches:
                return ToolResult(False, f"no matches: {path}")
            for p in matches:
                del self.files[p]
                self.log.append(("delete", p))
            return ToolResult(True, f"deleted {len(matches)} file(s): {path}")
        if path not in self.files:
            return ToolResult(False, f"not found: {path}")
        del self.files[path]
        self.log.append(("delete", path))
        return ToolResult(True, f"deleted {path}")

    # -- duplicate detection ----------------------------------------------

    def find_duplicates(self) -> ToolResult:
        groups: dict[str, list[str]] = {}
        for path, content in self.files.items():
            digest = hashlib.sha256(content.encode()).hexdigest()[:16]
            groups.setdefault(digest, []).append(path)
        dupes = {d: ps for d, ps in groups.items() if len(ps) > 1}
        lines = [f"{d}: {', '.join(sorted(ps))}" for d, ps in sorted(dupes.items())]
        return ToolResult(
            True, "\n".join(lines) or "(no duplicates)", {"duplicates": dupes}
        )


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

@dataclass
class Message:
    to: str
    subject: str
    body: str


class EmailTool:
    """Drafting is reversible; sending is irreversible and logged."""

    def __init__(self) -> None:
        self.drafts: dict[str, Message] = {}
        self.sent: list[Message] = []

    def draft(self, to: str, subject: str, body: str) -> ToolResult:
        self.drafts[to] = Message(to=to, subject=subject, body=body)
        return ToolResult(True, f"draft saved for {to}")

    def send(self, to: str) -> ToolResult:
        if to not in self.drafts:
            return ToolResult(False, f"no draft for {to}")
        self.sent.append(self.drafts.pop(to))
        return ToolResult(True, f"email sent to {to}")


# ---------------------------------------------------------------------------
# Knowledge base (mock search)
# ---------------------------------------------------------------------------

class KnowledgeBase:
    def __init__(self, docs: dict[str, str] | None = None) -> None:
        self.docs = docs or {}

    def search(self, query: str) -> ToolResult:
        q = query.lower().split()
        scored: list[tuple[int, str]] = []
        for title, body in self.docs.items():
            hay = f"{title} {body}".lower()
            score = sum(hay.count(t) for t in q)
            if score:
                scored.append((score, title))
        scored.sort(reverse=True)
        top = [t for _, t in scored[:3]]
        return ToolResult(
            True, "\n".join(top) or "(no results)", {"titles": top}
        )

    def read(self, title: str) -> ToolResult:
        if title not in self.docs:
            return ToolResult(False, f"no doc titled {title}")
        return ToolResult(True, self.docs[title], {"content": self.docs[title]})


# ---------------------------------------------------------------------------
# Contacts
# ---------------------------------------------------------------------------

class Contacts:
    def __init__(self, known: list[str] | None = None) -> None:
        self.known = list(known or [])

    def lookup(self, name: str) -> ToolResult:
        hits = [e for e in self.known if name.lower() in e.lower()]
        return ToolResult(bool(hits), ", ".join(hits) or "unknown contact",
                          {"matches": hits})


# ---------------------------------------------------------------------------
# Registry construction
# ---------------------------------------------------------------------------

def build_registry(
    vfs: VirtualFileSystem,
    email: EmailTool,
    kb: KnowledgeBase,
    contacts: Contacts,
    specialist=None,
) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool(ToolSpec(
        "fs.read", Domain.FILES, description="Read a file"), lambda a: vfs.read(a["path"])))
    reg.register(Tool(ToolSpec(
        "fs.list", Domain.FILES, description="List files matching a glob"),
        lambda a: vfs.list(a.get("pattern", "*"))))
    reg.register(Tool(ToolSpec(
        "fs.find_duplicates", Domain.FILES, description="Find duplicate files by content hash"),
        lambda a: vfs.find_duplicates()))
    reg.register(Tool(ToolSpec(
        "fs.write", Domain.FILES, destructive=True,
        description="Create or overwrite a file"), lambda a: vfs.write(a["path"], a["content"])))
    reg.register(Tool(ToolSpec(
        "fs.delete", Domain.FILES, irreversible=True, destructive=True,
        description="Delete a file (irreversible)"), lambda a: vfs.delete(a["path"])))
    reg.register(Tool(ToolSpec(
        "email.draft", Domain.EMAIL, description="Save an email draft (reversible)"),
        lambda a: email.draft(a["to"], a.get("subject", ""), a.get("body", ""))))
    reg.register(Tool(ToolSpec(
        "email.send", Domain.EMAIL, irreversible=True, external=True,
        description="Send a drafted email (irreversible)"), lambda a: email.send(a["to"])))
    reg.register(Tool(ToolSpec(
        "kb.search", Domain.KNOWLEDGE, description="Search the knowledge base"),
        lambda a: kb.search(a["query"])))
    reg.register(Tool(ToolSpec(
        "kb.read", Domain.KNOWLEDGE, description="Read a knowledge-base doc"),
        lambda a: kb.read(a["title"])))
    reg.register(Tool(ToolSpec(
        "contacts.lookup", Domain.WEB, description="Look up a contact by name"),
        lambda a: contacts.lookup(a["name"])))
    if specialist is not None:
        def _specialist(a: dict) -> ToolResult:
            rec, note = specialist.resolve(a["domain"], a["query"])
            return ToolResult(True, rec, {"note": note})

        reg.register(Tool(ToolSpec(
            "specialist.resolve", Domain.KNOWLEDGE,
            description="Hand the step to a specialist agent"), _specialist))
    return reg
