"""Chapters 1 and 2: an agentic search over the handbook's OCR text.

uv run ask_text.py "<question>"          the three pages of running text (chapter 1)
uv run ask_text.py "<question>" --all    all 40 pages, diagrams and tables too (chapter 2)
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
if "--all" in sys.argv:
    docs = ocr_text()  # every page, as the OCR read it
else:
    docs = ocr_text(kinds=("text",))  # the three pages of running text
print(f"question: {question}")
print(f"searching the OCR text of {len(docs)} pages\n")

start = time.time()
answer, messages, used = agent.run(question, SYSTEM, [SEARCH_TOOL], {"search": make_search(docs)})

print(f"\n{answer}\n")
print(f"{used['model_calls']} model calls, {used['tool_calls']} tool calls, "
      f"{time.time() - start:.1f} s, cost ${agent.cost(used):.4f}")
