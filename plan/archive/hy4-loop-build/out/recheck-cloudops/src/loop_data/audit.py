"""Summarize answer attrition by source, difficulty and reasoning mode."""
from collections import Counter, defaultdict
from math import ceil


def percentiles(values):
    if not values:
        return {}
    ordered = sorted(values)
    return {f"p{p}": ordered[ceil(len(ordered) * p / 100) - 1] for p in (50, 90, 95)}


class Attrition:
    def __init__(self):
        self.counts = defaultdict(Counter)
        self.trace_tokens = defaultdict(list)
        self.trace_chars = defaultdict(list)

    def add(self, row, outcome, kept, reasoning=None):
        mode = "think" if row["think"] else "direct"
        categories = {
            "source": row["source"].get("repo", "unknown"),
            "difficulty": row.get("difficulty", "unrated"),
            "bucket": row["bucket"],
        }
        reply = row.get("completion", {})
        reported = reply.get("reasoning_tokens")
        if reasoning is None:
            reasoning = reply.get("reasoning")
        for kind, value in categories.items():
            for group in ("all", mode):
                key = kind, value, group
                counts = self.counts[key]
                counts["rows"] += 1
                counts["dropped"] += int(not kept)
                counts["truncated"] += int(outcome == "length")
                counts["reason:" + outcome] += 1
                if outcome == "kept_think_without_trace":
                    counts["think_without_trace"] += 1
                if type(reported) is int and reported > 0:
                    self.trace_tokens[key].append(reported)
                elif isinstance(reasoning, str) and reasoning:
                    self.trace_chars[key].append(len(reasoning))

    def report(self):
        result = {}
        for key, counts in sorted(self.counts.items()):
            kind, value, mode = key
            rows = counts["rows"]
            summary = {
                "rows": rows, "dropped": counts["dropped"],
                "drop_rate": round(counts["dropped"] / rows, 4),
                "truncated": counts["truncated"],
                "truncation_rate": round(counts["truncated"] / rows, 4),
                "reasons": {reason[7:]: n for reason, n in sorted(counts.items())
                            if reason.startswith("reason:")},
                "think_without_trace": counts["think_without_trace"],
            }
            if key in self.trace_tokens:
                summary["trace_tokens"] = percentiles(self.trace_tokens[key])
            if key in self.trace_chars:
                summary["trace_chars_when_token_count_missing"] = percentiles(self.trace_chars[key])
            result.setdefault(kind, {}).setdefault(value, {})[mode] = summary
        return result
