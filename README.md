# Multimodal search

Code for the book *Multimodal Search*: search over scanned pages by their images, built one chapter at a time.

Each chapter has a git tag (`ch01`, `ch02`, …). `git checkout ch01` gives chapter 1's program.

Written for a Mac with Apple silicon. It may run on Windows or Linux with unexpected results; that is not tested.

## Run it

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Set your Anthropic API key: `export ANTHROPIC_API_KEY=...`
3. `uv run ask_text.py "In pulse mode, what is the fastest rate at which minimum impulses can be commanded?"`

`uv run pytest` runs the tests. They never call a model.

The pages are from a NASA handbook in the public domain; see [corpus/apollo-lm/README.md](corpus/apollo-lm/README.md).
