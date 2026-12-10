# The golden set (chapter 13)

`golden.jsonl`: 21 questions over the corpus, each with the pages that answer it, read from the page images.
8 hinge on an exact code or label printed on the page (`"exact": true`), such as relay K7 or alarm code 01210.

`uv run eval.py` scores retrieval only, five ways, with no model API call: recall@1, recall@3, nDCG@5 and, for the
8 exact-code questions, recall@3.

Not run: comparing the answers themselves (each question asked of the agent on page images, and of an agent over the
pages read into text, with each answer judged). Estimated at about $1.10 in Claude calls for the 21 questions.
