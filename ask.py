"""Chapter 8 on: ask a question; an agent searches the page images and answers.
Chapter 9: then the page it cites opens, with the matching cells boxed.
Chapter 10: the answer is checked in code first.

uv run ask.py "<question>"
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from mmsearch import agent, check, highlight, store
from mmsearch.model import Embedder, PageVectors
from mmsearch.page_tools import READ_PAGE_TOOL, SEARCH_TOOL, PageTools
from mmsearch.pages import load_image

SYSTEM = (
    "You answer questions about the Apollo Lunar Module operations handbook from images of its pages. "
    "Use the search tool to find pages. If the pages you get don't answer the question, search again with other "
    "words, or read a neighbouring page. Answer only from what you can see on the pages, and end each sentence "
    "with the page it came from, like [p200]. "
    "Then add one last line, 'Look for: ' followed by the words printed on the page where the answer is shown, "
    "exactly as printed, including the part's label or number if it has one."
)

question = sys.argv[1]
print(f"question: {question}\n")
start = time.time()
embedder, client = Embedder(), store.open_db()
tools = PageTools(embedder, client)

reply, messages, used = agent.run(question, SYSTEM, [SEARCH_TOOL, READ_PAGE_TOOL], tools.handlers())
answer, look_for = highlight.split_look_for(reply)
print(f"\n{answer}\n")
print(f"{agent.calls(used)}, pages seen {sorted(tools.seen)}, "
      f"{time.time() - start:.1f} s, cost ${agent.cost(used):.4f}")

# The check: every sentence cites a page that the agent's own tool calls returned.
problems = check.check(answer, tools.seen)
if problems:
    print("check: failed")
    for sentence, reason in problems:
        print(f"  {reason}: {sentence}")
else:
    print(f"check: passed (every sentence cites a page the agent's tools returned)")

# Showing where: on the first page the answer cites, the cells that best match the words to look for.
pages = highlight.cited_pages(answer)
if pages and look_for and not problems:
    page = pages[0]
    point = client.retrieve(store.COLLECTION, [page], with_vectors=["cells"])[0]
    pv = PageVectors(np.array(point.vector["cells"]), point.payload["first_cell"], *point.payload["grid"])
    vectors, tokens = embedder.embed_query(look_for)
    marked, zoom = highlight.draw(load_image(page), pv, highlight.matched_cells(vectors, tokens, pv))
    Path("out").mkdir(exist_ok=True)
    marked.save(f"out/answer_p{page}.png")
    zoom.save(f"out/answer_p{page}_zoom.png")
    print(f"page {page}, looking for {look_for!r}: out/answer_p{page}.png, out/answer_p{page}_zoom.png")
    if not os.environ.get("MMS_NO_OPEN"):
        subprocess.run(["open", f"out/answer_p{page}_zoom.png"])
