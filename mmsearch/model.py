"""The retrieval model, ColQwen2: page images and questions in, vectors out."""
from dataclasses import dataclass

import numpy as np
import torch
from transformers import ColQwen2ForRetrieval, ColQwen2Processor
from transformers.utils import logging

logging.set_verbosity_error()  # keep the library's loading messages off the screen
logging.disable_progress_bar()

MODEL_ID = "vidore/colqwen2-v1.0-hf"


def pick_device() -> str:
    """The Mac's GPU (mps) if there is one, else an NVIDIA GPU (cuda), else the CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class PageVectors:
    """One page's vectors: a few for the processor's prompt, then one per cell of the page's grid."""
    vectors: np.ndarray  # shape (number of vectors, 128), each of length 1
    first_cell: int      # index of the first cell's vector
    rows: int            # the grid of cells: rows x cols, each cell 28 x 28 pixels
    cols: int

    @property
    def cells(self) -> np.ndarray:
        """Only the cells' vectors, row by row from the top left."""
        return self.vectors[self.first_cell:self.first_cell + self.rows * self.cols]


class Embedder:
    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        # Half-size numbers (bfloat16) on a GPU; full size on the CPU, where bfloat16 is slow.
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.model = ColQwen2ForRetrieval.from_pretrained(MODEL_ID, dtype=dtype).to(self.device).eval()
        self.processor = ColQwen2Processor.from_pretrained(MODEL_ID)
        self.image_token_id = self.model.config.vlm_config.image_token_id

    def prepare(self, images):
        """The processor resizes each page and cuts it into 14 x 14-pixel patches."""
        return self.processor(images=images, return_tensors="pt").to(self.device)

    def embed_pages(self, images) -> list[PageVectors]:
        """Turn page images into vectors, one PageVectors per image."""
        batch = self.prepare(images)
        with torch.no_grad():
            out = self.model(**batch).embeddings  # (images, tokens, 128)
        pages = []
        for i in range(len(images)):
            keep = batch["attention_mask"][i].bool()          # drop padding
            ids = batch["input_ids"][i][keep].cpu().numpy()
            vectors = unit_length(out[i][keep].float().cpu().numpy())
            is_cell = ids == self.image_token_id
            _, h, w = batch["image_grid_thw"][i].tolist()     # the grid in 14-pixel squares
            rows, cols = h // 2, w // 2                       # 2 x 2 squares are merged into one cell
            assert is_cell.sum() == rows * cols
            pages.append(PageVectors(vectors, int(np.argmax(is_cell)), rows, cols))
        return pages

    def embed_query(self, text: str) -> tuple[np.ndarray, list[str]]:
        """Turn text into one vector per token (word piece). Returns the vectors and the tokens."""
        batch = self.processor(text=[text], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**batch).embeddings[0]
        keep = batch["attention_mask"][0].bool()
        tokens = self.processor.tokenizer.convert_ids_to_tokens(batch["input_ids"][0][keep].cpu().tolist())
        tokens = [t.replace("Ġ", "").replace("Ċ", "\\n") for t in tokens]  # the tokenizer's marks for space and newline
        return unit_length(out[keep].float().cpu().numpy()), tokens


def unit_length(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length exactly 1. The model's half-size numbers leave them a little off,
    and Qdrant's cosine scales them anyway; doing it here keeps our numpy scores equal to Qdrant's."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
