# Evident AI · Research agent with citations

Ask a question across a small collection of English documents. Evident builds an extractive summary, highlights the answer span in each source and cites the file, page and sentence. It runs on the CPU with no API key.

## Run locally

Use Python 3.12 (tested on Linux). Start from a terminal.

```bash
git clone https://github.com/pranathi-a11y/evident-ai.git
cd evident-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reader.py
python -m api.ask
```

On Windows use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

The reader downloads about 64 MB from [Hugging Face](https://huggingface.co/Xenova/distilbert-base-cased-distilled-squad) on first use, checks both SHA-256 hashes and prints **Bengaluru**. Allow internet access for this step. The temporary directory caches the weights until cleared. If downloads fail, check network access and retry the reader. A checksum mismatch requires reviewing the upstream files before changing hashes.

Open [localhost](http://127.0.0.1:8000) in a browser. Keep the terminal running. Press Ctrl+C to stop.

## Two-minute demo

The three [fictional field reports](samples/demo.json) load automatically. Click any suggested question or type your own.

| Question | Expected finding |
| --- | --- |
| Compare North and South first quarter output | North produced 18,400 kWh [1]. South produced 23,600 kWh [2]. The difference is 5,200 kWh [1][2]. |
| Who was the independent auditor? | Greenline Labs [1] |
| What was the project budget? | Insufficient evidence, with no invented citation |

Expand each numbered passage to verify its exact wording. Copy with sources includes the references. **Replace sources** swaps the whole collection. Choose up to eight distinct UTF-8 TXT, Markdown or text-based PDF files together. Keep files below 2.95 MB combined, 40 pages per PDF and 160,000 extracted characters total. Use demo restores the sample.

[All ten questions and actual cited responses](samples/answers.json) · [Evaluation cases and expected sources](tests/test_agent.py)

## How it works

1. **Read.** The browser sends the question and files to [the Python handler](api/ask.py). pypdf extracts each page independently. The application keeps document text in request memory. Local mode sends no documents to a model provider.
2. **Retrieve.** [research.py](research.py) splits pages at sentence boundaries. Long passages use 120-word windows with 20 words of overlap. It normalizes case, removes common words and maps a small set of aliases, for example output and generated.
3. **Check support.** Each question term gets weight `1 + log((N+1)/(df+1))`, with N passages and df passages containing the term. A passage scores the fraction of total question weight it covers. Keep up to four passages scoring at least 0.56 and within 0.12 of the best. Require coverage of all query terms across these passages. For simple questions require all terms together in each passage. These are heuristics, not probabilities.
4. **Read closely.** [reader.py](reader.py) runs a quantized DistilBERT model fine-tuned on SQuAD using ONNX Runtime. For each question and passage pair it maximizes the sum of start and end logits over spans of up to 32 context tokens. Character offsets map predictions to visible highlights. The team behind the pretrained model did the training.
5. **Compose.** Each finding retains the source sentence with normalized whitespace and a reference generated from its metadata. This preserves units and qualifiers. For two comparable passages with supported whole numbers in kWh or panels, a question containing “compare” also triggers an absolute difference calculation. No free-form language generation is used.

## Verify

From the repository root with the environment active, run

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/test_agent.py > reproduced.json
```

The second command uses a POSIX shell. The five tests include eight answerable and two unsupported examples, a generated two-page PDF, invalid inputs, cross-site attribution and a decimal guard. The example test checks expected answer fragments, source order, citation markers and highlight containment. These small regression cases do not measure general accuracy.

## Tradeoffs and limits

- Keyword retrieval is fast and easy to inspect. Unseen synonyms and pronouns can cause missed answers. Overlapping terms can also point to unrelated evidence. The reader can select a plausible span even when the fact is missing. Inspect the full quote.
- Extractive summaries avoid newly invented wording but can repeat information. The agent cannot reconcile conflicting sources or verify that two measurements cover the same period. Only compare like quantities.
- English prose works best. Scans need OCR, tables may lose structure and multiple columns can change reading order. Sentence numbers are relative to the extracted page. Plain text uses page 1.
- The local HTTP server is for trusted demo files. A hosted instance receives documents on every query. Public production use would need authentication, rate limits and stronger PDF resource isolation.
- Next steps would be a held-out paraphrase set, comparison with embedding retrieval and a reader trained to detect unanswerable questions.

AI coding assistance was used for implementation, testing and documentation.
