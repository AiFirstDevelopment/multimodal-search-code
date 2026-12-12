"""Time what the Tensors chapter compares, on this machine: the question's 24 vectors against page 200's 755 as a
Python loop of dot products and as one matrix multiplication, and 4 pages of one size through the model one at a
time and as one batch.

uv run tensor_timing.py > runs/ch00t-timing.txt
"""

import platform
import time
from datetime import datetime, timezone

import torch
from PIL import Image
from transformers import ColQwen2ForRetrieval, ColQwen2Processor
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()

MODEL_ID = "vidore/colqwen2-v1.0-hf"
QUESTION = "Which relay handles a manual start of the descent engine?"
PAGES = ["n184.jpg", "n200.jpg", "n201.jpg", "n307.jpg"]  # all 1,200 x 1,533 pixels


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def best_of(fn, device, n=5):
    """The fastest of n runs, in seconds, after one warm-up run."""
    fn()
    sync(device)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - t)
    return min(times)


def main():
    print("$ uv run tensor_timing.py")
    print()
    print(f"date     {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    print(f"machine  {platform.system()} {platform.machine()}, macOS {platform.mac_ver()[0]}, torch {torch.__version__}")
    print("timings  the fastest of 3 runs (loop, model) or 5 runs (multiplication), after one warm-up run")
    print()
    processor = ColQwen2Processor.from_pretrained(MODEL_ID)
    model = ColQwen2ForRetrieval.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("mps").eval()
    images = [Image.open(f"corpus/apollo-lm/pages/{p}") for p in PAGES]

    with torch.no_grad():
        page = model(**processor(images=[images[1]], return_tensors="pt").to("mps")).embeddings[0].float()
        q = model(**processor(text=[QUESTION], return_tensors="pt").to("mps")).embeddings[0].float()
    page = page / page.norm(dim=1, keepdim=True)
    q = q / q.norm(dim=1, keepdim=True)
    print(f"query {list(q.shape)}, page 200 {list(page.shape)}: {q.shape[0]} x {page.shape[0]} = "
          f"{q.shape[0] * page.shape[0]:,} dot products")

    qc, pc = q.cpu(), page.cpu()

    def loop():
        return [[float(qc[i] @ pc[j]) for j in range(pc.shape[0])] for i in range(qc.shape[0])]

    t_loop = best_of(loop, "cpu", n=3)
    t_cpu = best_of(lambda: qc @ pc.T, "cpu")
    t_mps = best_of(lambda: q @ page.T, "mps")
    same = torch.allclose(torch.tensor(loop()), qc @ pc.T, atol=1e-5)
    print(f"python loop of dot products, cpu   {t_loop * 1000:10.3f} ms")
    print(f"one matrix multiplication, cpu     {t_cpu * 1000:10.3f} ms")
    print(f"one matrix multiplication, mps     {t_mps * 1000:10.3f} ms")
    print(f"same [24, 755] table both ways     {same}")
    print()

    batches = [processor(images=[im], return_tensors="pt").to("mps") for im in images]
    batch4 = processor(images=images, return_tensors="pt").to("mps")
    print("4 pages, each 1,200 x 1,533:", ", ".join(PAGES))
    print(f"batch of 4: input_ids {list(batch4['input_ids'].shape)}, pixel_values {list(batch4['pixel_values'].shape)}")

    def one_by_one():
        with torch.no_grad():
            return [model(**b).embeddings for b in batches]

    def as_batch():
        with torch.no_grad():
            return model(**batch4).embeddings

    t_one = best_of(one_by_one, "mps", n=3)
    t_batch = best_of(as_batch, "mps", n=3)
    print(f"model, 4 calls of 1 page, mps      {t_one:10.3f} s")
    print(f"model, 1 call of 4 pages, mps      {t_batch:10.3f} s")


if __name__ == "__main__":
    main()
