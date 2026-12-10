"""Checking the answer in code: every sentence must rest on a page the agent's own tools returned.

What this cannot check: whether the page really says what the sentence says. There is no text to compare against,
only images; that would take another model call.
"""
import re


def sentences(answer: str) -> list[str]:
    """Split an answer into sentences (a citation stays with the sentence it follows)."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])|(?<=\])\s+(?=[A-Z\"'(])|\n+", answer.strip())
    return [p.strip() for p in parts if p.strip()]


def check(answer: str, seen: set[int]) -> list[tuple[str, str]]:
    """Return the problems: (sentence, reason). An empty list means the answer passed.

    A sentence is cited by the [pN] it contains or, if it has none, by the next citation in its own paragraph.
    """
    problems = []
    for paragraph in re.split(r"\n\s*\n", answer.strip()):  # paragraphs are separated by a blank line
        waiting = []
        for s in sentences(paragraph):
            cited = [int(p) for p in re.findall(r"\[p(\d+)\]", s)]
            if not cited:
                waiting.append(s)  # it takes the next citation in this paragraph
                continue
            for sentence in waiting + [s]:
                for page in cited:
                    if page not in seen:
                        problems.append((sentence, f"cites page {page}, which no tool call returned"))
            waiting = []
        problems += [(s, "cites no page") for s in waiting]  # nothing after them in the paragraph cites a page
    return problems
