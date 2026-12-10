"""Chapter 8 on: ask a question; an agent searches the page images and answers.

uv run ask.py "<question>"
"""
import sys
import time

from mmsearch import agent, store
from mmsearch.model import Embedder
from mmsearch.page_tools import READ_PAGE_TOOL, SEARCH_TOOL, PageTools

SYSTEM = (
    "You answer questions about the Apollo Lunar Module operations handbook from images of its pages. "
    "Use the search tool to find pages. If the pages you get don't answer the question, search again with other "
    "words, or read a neighbouring page. Answer only from what you can see on the pages, and end each sentence "
    "with the page it came from, like [p200]."
)

question = sys.argv[1]
print(f"question: {question}\n")
start = time.time()
tools = PageTools(Embedder(), store.open_db())

answer, messages, used = agent.run(question, SYSTEM, [SEARCH_TOOL, READ_PAGE_TOOL], tools.handlers())

print(f"\n{answer}\n")
print(f"{agent.calls(used)}, pages seen {sorted(tools.seen)}, "
      f"{time.time() - start:.1f} s, cost ${agent.cost(used):.4f}")
