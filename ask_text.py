"""Chapter 1: a simple agentic search over the handbook's text pages.

uv run ask_text.py "<question>"
"""
import sys
import time

from mmsearch import agent
from mmsearch.corpus import ocr_text
from mmsearch.text_tools import SEARCH_TOOL, make_search

SYSTEM = (
    "You answer questions about the Apollo Lunar Module operations handbook. "
    "Use the search tool to find pages; search again with other words if the pages don't answer. "
    "Answer only from the pages you found, and end each sentence with the page it came from, like [p196]."
)

question = sys.argv[1]
docs = ocr_text(kinds=("text",))  # the three pages of running text
print(f"question: {question}")
print(f"searching {len(docs)} pages of text\n")

start = time.time()
answer, messages, used = agent.run(question, SYSTEM, [SEARCH_TOOL], {"search": make_search(docs)})

print(f"\n{answer}\n")
print(f"{used['model_calls']} model calls, {used['tool_calls']} tool calls, "
      f"{time.time() - start:.1f} s, cost ${agent.cost(used):.4f}")
