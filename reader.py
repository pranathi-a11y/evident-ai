"""Extract short answer spans using quantized DistilBERT on CPU."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import tempfile

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE = "https://huggingface.co/Xenova/distilbert-base-cased-distilled-squad/resolve/main/"
HASHES = {
    "tokenizer.json": "343989712a36cd8b253efeaf8baf6a08b9d2583f78e395e83832e8ee9f8d8ee1",
    "onnx/model_quantized.onnx": "fb134f63a53c22ce070ccaedd3a299b57ed546e71ab391579e418e8d0bd69ee6",
}


def artifact(name):
    path = Path(tempfile.gettempdir()) / ("evident-" + HASHES[name])
    if not path.exists() or sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        with urlopen(BASE + name, timeout=45) as response:
            data = response.read(75_000_000)
        if sha256(data).hexdigest() != HASHES[name]:
            raise OSError("Unexpected model checksum")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(data)
        Path(f.name).replace(path)
    return str(path)


@lru_cache(maxsize=1)
def load():
    tokenizer = Tokenizer.from_file(artifact("tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return tokenizer, ort.InferenceSession(artifact("onnx/model_quantized.onnx"), options)


def extract(question, passage):
    tokenizer, model = load()
    tokens = tokenizer.encode(question, passage)
    start, end = model.run(None, {"input_ids": np.array([tokens.ids], dtype=np.int64),
                                  "attention_mask": np.array([tokens.attention_mask], dtype=np.int64)})
    # Only allow contiguous spans inside the evidence, never inside the question.
    context = [i for i, seq in enumerate(tokens.sequence_ids) if seq == 1]
    if not context:
        return ""
    _, i, j = max((float(start[0, i] + end[0, j]), i, j)
                  for i in context for j in range(i, min(i + 32, context[-1] + 1)))
    return passage[tokens.offsets[i][0]:tokens.offsets[j][1]].strip()


if __name__ == "__main__":
    print(extract("Where is the station?", "The station is in Bengaluru."))
