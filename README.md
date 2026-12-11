# Multimodal search

Code for the book *Multimodal Search*: search over scanned pages by their images. A vision model turns every small
square of a page into a vector; a question's words are matched against those squares; an agent (Claude) decides what
to search for, reads the pages that come back and answers, and the page it cites opens with the matching squares
boxed. No page is read into text first.

The pages are 40 scans of the Apollo Lunar Module operations handbook, a 1969 manual prepared by Grumman for NASA,
from the Internet Archive's scan ([corpus/apollo-lm/README.md](corpus/apollo-lm/README.md)).

## What you need

- A Mac with Apple silicon. It may run on Windows or Linux with unexpected results; that is not tested.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.12 and everything else.
- An Anthropic API key, for the agent. Each question costs about $0.02 to $0.07.
- About 6 GB of disk: the first run downloads the retrieval model, ColQwen2 (4.4 GB), from Hugging Face.

## Run it

```
git clone https://github.com/AiFirstDevelopment/multimodal-search-code.git
cd multimodal-search-code
uv run ingest.py
export ANTHROPIC_API_KEY=your-key
uv run ask.py "Which relay handles a manual start of the descent engine?"
```

`ingest.py` embeds the 42 images and stores them in a Qdrant database in `data/qdrant` (about 2 minutes on a Mac's
GPU, after the download). `ask.py` prints each search, the answer, the check and the cost, and opens the cited page
zoomed, with the matching squares boxed (also saved in `out/`).

`uv run pytest` runs the tests. They never call a model.

## One chapter at a time

Each chapter of the book has a git tag; `git checkout ch06` gives chapter 6's program. Every real run is saved in
[runs/](runs/), with its cost in [runs/ledger.json](runs/ledger.json).

| tag | chapter | run |
|---|---|---|
| `ch01` | A simple agentic search over text | `uv run ask_text.py "<question>"` |
| `ch02` | Where text search breaks | `uv run find_word.py K7`, `uv run ask_text.py "<question>" --all` |
| `ch03` | How a model sees a picture | `uv run see.py 200` |
| `ch04` | One vector per page, cosine similarity | `uv run similar.py "<question>"` |
| `ch05` | A vector database (Qdrant, local mode) | `uv run ingest.py`, `uv run search.py "<query>"` |
| `ch06` | One vector per square: MaxSim | `uv run search.py "<query>"` (and `--pooled`), `uv run maxsim.py "<question>" 200` |
| `ch07` | Running the model | `uv run ingest.py [--device mps\|cuda\|cpu]` |
| `ch08` | The agent over page images | `uv run ask.py "<question>"` |
| `ch09` | Showing where | the boxed page `ask.py` opens |
| `ch10` | Checking the answer | the check `ask.py` prints |
| `ch11` | Making it fast | `uv run fast.py "<question>"` |
| `ch12` | Beyond scanned pages: a chart and a slide | `uv run search.py "descent engine thrust at full throttle"` |
| `ch13` | Measuring it | `uv run eval.py` |
| `ch14` | Shipping it | `uv run reindex.py`; `QDRANT_URL` for a Qdrant server |
| `ch15` | Run it yourself | this README |

## Experiments

Each experiment the book reports is one script with one command. It prints every number the book quotes, and its full
output is saved in [runs/](runs/), headed with the date, the model and its revision, the versions of `torch` and
`transformers`, and the device, with a time for each step. Its arithmetic is tested without the model in `tests/`.

| experiment | command | output | tests |
|---|---|---|---|
| Appendix C: a label split by a cell edge (page 200: where the edges fall around K7 and K3; how far K7 reaches into other cells' vectors; each token of the query `K7` against each cell; the page moved 55 ways so that edges cut K7, with page 200's rank and the highlight) | `uv run split.py` (GPU), `uv run split.py --device cpu` (steps 1 to 3, 32-bit numbers) | `runs/appc-split-mps-1.txt`, `runs/appc-split-mps-2.txt` (the same command again), `runs/appc-split-cpu.txt`; pictures in `out/split/` | `tests/test_appc_split.py` |

`split.py` needs `uv run ingest.py` first: it ranks page 200 against the stored pages.

`runs/ch06-maxsim-200.txt` and `runs/ch00-maxsim-200-relay-query.txt` were saved by an older `maxsim.py` whose
"where" column says "cell row r, column c". That cell is not the best-matching cell itself: it is the best cell
moved one column to the right, the cell the highlight takes. `maxsim.py` now labels it so; the numbers are the same.

## Using a Qdrant server

Set `QDRANT_URL` (and `QDRANT_API_KEY` for Qdrant Cloud) and every script uses that server instead of `data/qdrant`.
With Docker Desktop running, a server on your own Mac is one command:

```
docker run -d --name mmsearch-qdrant -p 6333:6333 qdrant/qdrant
export QDRANT_URL=http://localhost:6333
uv run ingest.py
```

The searches then give the same pages and scores as local mode.

## Layout

```
ask_text.py, find_word.py   chapters 1-2: text search and its limit
see.py, similar.py          chapters 3-4: the grid, one vector per page
ingest.py, search.py        chapters 5-7: the vector database
maxsim.py                   chapter 6: MaxSim by hand
ask.py                      chapters 8-10: the agent, the highlight, the check
fast.py, eval.py            chapters 11, 13
reindex.py                  chapter 14
split.py                    appendix C: a label split by a cell edge
mmsearch/                   the code they share (model, store, tools, agent loop, check, highlight)
corpus/apollo-lm/           the page images, their catalogue, OCR and readings
evals/golden.jsonl          21 questions with the pages that answer them
tests/                      pytest, one file per chapter
```

## Licence

The code is MIT ([LICENSE](LICENSE)). The handbook pages are from the Internet Archive's scan of a 1969 manual
prepared by Grumman for NASA ([corpus/apollo-lm/README.md](corpus/apollo-lm/README.md)). The retrieval model,
[`vidore/colqwen2-v1.0-hf`](https://huggingface.co/vidore/colqwen2-v1.0-hf), is Apache 2.0, as is the model it is
built on, [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct); it is downloaded, not included.
