from bpe_tokenizer import RegexTokenizer
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).absolute().parent.parent.parent

tokenizer = RegexTokenizer()

dataset_path = PROJECT_ROOT / "datasets" / "TinyStoriesV2-GPT4-train.txt"
tokenizer_path = PROJECT_ROOT / "checkpoints" / "tokenizer" / "tok_v2_ts_50mb.model"
filesave_path = PROJECT_ROOT / "datasets" / "train.bin"
tokenizer.load(tokenizer_path)

CHUNK_SIZE = 10 * 1024 * 1024  # 10 MB per iteration

with open(dataset_path, "r", encoding="utf-8") as fin, open(filesave_path, "wb") as fout:
    leftover = ""
    while True:
        raw = fin.read(CHUNK_SIZE)
        if not raw:
            if leftover:
                ids = tokenizer.encode(raw)
                np.array(ids, dtype = np.uint16).tofile(fout)
            break

        text = leftover + raw
        last_sep = text.rfind("<|endoftext|>")
        if last_sep != -1:
            split_idx = last_sep + len("<|endoftext|>")
            to_encode = text[:split_idx]
            leftover = text[split_idx:]
        else:
            to_encode = text
            leftover = ""

        ids = tokenizer.encode(to_encode)
        np.array(ids, dtype=np.uint16).tofile(fout)
