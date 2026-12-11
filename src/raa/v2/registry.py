"""Tool registry + output-field dependency graph (PRD 5.3, FR3). Unknown tools are cautious."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolMeta:
    read_only: bool = False
    reversible: bool = False
    external: bool = True
    destructive: bool = True
    outputs: tuple = ()  # slot types this read-only tool can return (email, path, ...)


CAUTIOUS = ToolMeta()  # unknown tool: treated as an external, irreversible, destructive write

_SLOT_KEYWORDS = (("email", "email"), ("to", "email"), ("phone", "phone"), ("number", "phone"),
                  ("path", "path"), ("file", "path"), ("order", "order_id"), ("date", "date"),
                  ("account", "account_id"), ("address", "address"))


def slot_type(name: str):
    """Slot type from an argument name; None (preference/intent) means only the user knows."""
    n = name.lower()
    for kw, t in _SLOT_KEYWORDS:
        if n == kw or kw in n.split("_"):
            return t
    return None


class Registry:
    def __init__(self, tools: dict | None = None, lookup_counts: dict | None = None):
        self.tools = dict(tools or {})
        self.counts = dict(lookup_counts or {})  # (tool, slot_type) -> (s, n) from the training split

    def get(self, tool: str) -> ToolMeta:
        return self.tools.get(tool, CAUTIOUS)

    def providers(self, stype) -> list:
        """Read-only tools whose declared outputs include this slot type."""
        if stype is None:
            return []
        return sorted(t for t, m in self.tools.items() if m.read_only and stype in m.outputs)

    def p_found(self, stype) -> float:
        """P(a lookup returns a value) = (s+1)/(n+2), best provider; 0 when no tool can supply it."""
        best = 0.0
        for t in self.providers(stype):
            s, n = self.counts.get((t, stype), (0, 0))
            best = max(best, (s + 1) / (n + 2))
        return best

    @classmethod
    def from_tool_list(cls, tools: list, lookup_counts: dict | None = None) -> "Registry":
        """tools: [{"name", "read_only", "reversible", "external", "destructive", "outputs"}]."""
        meta = {}
        for t in tools:
            ro = bool(t.get("read_only", False))
            meta[t["name"]] = ToolMeta(ro, bool(t.get("reversible", ro)), bool(t.get("external", False)),
                                       bool(t.get("destructive", False)), tuple(t.get("outputs", ())))
        return cls(meta, lookup_counts)
