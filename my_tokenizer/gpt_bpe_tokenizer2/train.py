""" 
Tokenizer v2.0- 
Created a much faster and efficient BPE tokenizer in Rust which can be imported as given below, it can be accessed here at: https://github.com/AkshatWM/bpetokenizer

-Suitable for training on much larger vocabs and datasets
-Takes significantly less time to train

Works on similar principles, just smarter algorithms-
get_stats- counts pairs over the unique pretokenized words only, weighted by how often each word occurs, so each merge rescans the unique words instead of every chunk in the corpus

merge- in the rust version, merge works in place instead of creating new arrays

train- deduped the tokens in the training algo, ties are broken deterministically (highest count, then lowest pair), and the highest id is reserved for <|endoftext|>
"""

from bpe_tokenizer import RegexTokenizer
from pathlib import Path
import time

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
file_path = project_root / "datasets" / "TinyStoriesV2-GPT4-train-tokenizer-50mb.txt"

VOCAB_SIZE = 8192

with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = RegexTokenizer()

t0 = time.perf_counter()
tokenizer.train(text, VOCAB_SIZE)
print(f"Time to Train: {(time.perf_counter() - t0):.2f}s")

t1 = time.perf_counter()
ids = tokenizer.encode(text)
print(f"Encode Time: {(time.perf_counter() - t1):.2f}s")
print(f"Tokens: {len(ids):,} | Compression: {len(text.encode('utf-8')) / len(ids):.2f} bytes/token")

t2 = time.perf_counter()
decoded = tokenizer.decode(ids)
print(f"Decode Time: {(time.perf_counter() - t2):.2f}s")

assert text == decoded, "decoded text does not match the original"

assert tokenizer.encode("<|endoftext|>") == [VOCAB_SIZE - 1]
assert tokenizer.decode([VOCAB_SIZE - 1]) == "<|endoftext|>"

save_path = project_root / "checkpoints" / "tokenizer" / "tok_v2_ts_50mb"
tokenizer.save(save_path)

loaded = RegexTokenizer()
loaded.load(str(save_path) + ".model")

assert loaded.encode(text) == ids
assert loaded.decode(ids) == text
