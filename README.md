# NoteLens — Chat with Personal Notes

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![Local](https://img.shields.io/badge/Execution-local--first-168c80) ![Tests](https://img.shields.io/badge/Tests-16%20passing-237a57)

**A local, source-grounded study assistant for PDFs and text files.** Ask questions across a small document collection, see the exact supporting excerpts and their source pages, and optionally generate an answer using a real local language model. No API key is necessary. The example documents are fictional; do not publish private notes.

## Quick start (PyCharm / Windows / Linux)

Clone this repository or download its ZIP from GitHub:

```bash
git clone https://github.com/Saif-238/notelens-rag.git
cd notelens-rag
```

Python 3.10+ recommended. Open the extracted project folder. In its terminal:
```bash
python -m pip install -r requirements.txt
python app.py
```
Open **http://127.0.0.1:8765** in a browser. Ask a question, upload an authorized PDF/TXT/MD, or reset the demo corpus. Uploaded files are indexed in memory and are not saved by this app. Use Ctrl+C to stop the server.

For a CLI:
```bash
python main.py -q "What does LEFT JOIN preserve?"
python main.py --notes notes
```
Use a different local folder with `--notes` if desired. No network is needed for the extractive mode after installation.

### Optional local generative RAG

The default is **source-backed extractive retrieval**, not an LLM pretending to write answers. To use the real small language model:
```bash
python -m pip install -r requirements-llm.txt
python app.py --llm
# or:
python main.py --llm -q "What does LEFT JOIN preserve?"
```
This downloads [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) public model weights on the first run. CPU inference is supported. Model weights are excluded from the ZIP. To use a previously downloaded snapshot: `python app.py --llm --model /path/to/model`.

The original model was tested using an offline local snapshot downloaded from Hugging Face. The model receives selected text excerpts only. Generated answers are labelled **generated-unverified** and may be incomplete or incorrect. Exact source evidence remains visible. The model does not train on your documents. If it fails during generation, the application returns the exact extracts. Prefer extractive mode for faithful study references.

## Optional fictional banking-policy example

Try uploading [Virtual Bank IT Policies](examples/Virtual_Bank_IT_Policies.txt) to the running local app and ask: **Which team handles internet outages?** This is a synthetic training document for a banking helpdesk scenario. It contains no real bank policies, credentials, or customer data. It is outside the default study-note corpus so benchmark results remain unchanged.

## Colab

Upload the project ZIP to Colab's Files panel (rename it `Chat_With_Personal_Notes_RAG.zip` if downloaded from GitHub), then open `notebooks/NoteLens_RAG.ipynb` in Google Colab. Run the 12 code cells in order; Cells 11–12 are optional LLM steps. The ZIP extraction and project-path cells explain local vs Colab use; they detect the folder inside a GitHub-generated ZIP. The model is local to the notebook runtime; if you use Colab, your uploaded notes reside on its hosted runtime. Use demo notes rather than sensitive documents. Run app.py locally rather than exposing an unprotected web service on Colab.

## System design

```mermaid
flowchart LR
  A[PDF / TXT / MD] --> B[Text extraction / page tracking]
  B --> C[Sentence-aware chunking]
  C --> D[Word and char TF-IDF indexes]
  Q[Question] --> E[Cosine similarity / Top 3]
  D --> E
  E --> F{Evidence coverage gate}
  F -->|insufficient| U[Abstain]
  F -->|supported| G[Ranked verbatim excerpts]
  G --> H[Answer with source/page]
  G --> I["Optional local SmolLM2 draft"]
  I --> J["Draft + exact evidence; verify"]
```

### Technical decisions

- Three text PDFs (two pages each) + three TXT files form the original six-document corpus. PDF page numbers and TXT section numbers are preserved.
- Segment into up to 120-word chunks, splitting long sentences with overlap. Sparse TF-IDF word unigrams/bigrams and character 3–5 grams combine 70% / 30%; dot product on normalized TF-IDF vectors acts as cosine similarity.
- Weighted lexical coverage and minimum similarity form a conservative relevance gate; normalized plural terms and discriminative IDF improve matches. The gate is heuristic, not a proof of correctness. Excerpts are ranked by sentence-level coverage and selected from supporting chunks.
- Source citations are attached to verbatim excerpts (PDF page or TXT section). The optional LLM draft shows supporting passages but citation labels are **not** verified claim-by-claim.
- The HTTP app uses a loopback-only server, renders untrusted text as text, rejects unsupported types/cross-origin writes, limits file sizes, and has no external API calls. It is a single-user demonstration, not a hardened internet-facing service.

## Evaluation — actual measured results

Tests run with Python 3.12 and scikit-learn 1.8.0, pypdf 6.21.4. Six documents, 25 chunks. 16 unit/integration tests passed. CLI and actual server entrypoint were smoke-tested.

| Benchmark | N answerable / unknown | Recall@3 | MRR | Required phrase coverage | Answerable response | Unknown abstention |
|---|---:|---:|---:|---:|---:|---:|
| Original baseline v1 | 20 / 6 | 100% | 0.975 | 60% | 75% | 100% |
| v2 extractive (same-set regression) | 20 / 6 | 100% | 0.950 | 80% | 90% | 100% |
| v2 extractive (fresh post-development check) | 9 / 3 | 100% | 1.000 | 77.8% | 100% | 100% |
| v2 optional local SmolLM2 (same-set check) | 20 / 6 | 100% | 0.950 | 40% | 90% | 100% |

![Measured benchmark](results/evaluation_summary.svg)

- Recall@3 is the fraction of answerable queries whose expected source **and PDF page where relevant** appeared in the top three.
- MRR averages reciprocal rank of first matching source/page.
- Required phrase coverage checks whether all exact case-insensitive reference phrases are present in the output. It penalizes paraphrases and is not a semantic factual-accuracy score.
- Unknown abstention is a small check, not a guarantee of safety. For example, near-domain future/personal questions may still return irrelevant extracts. This requires broader testing before deployment.
- v1 and v2 regression scores use the same 26 cases; v2 was developed using separate probes and general improvements; fresh 12 questions provide an additional check, not an independently sampled production benchmark. Optional small model underperformed on phrase coverage and may hallucinate, so extractive is the default. No human accuracy claim is made.

Run your own checks:
```bash
python -m unittest discover -s tests -v
python evaluate.py
python evaluate.py --fresh
python evaluate.py --llm
```
The JSON metrics and per-question CSVs in `results/` contain the actual answers, source rankings, verdicts and abstentions; no figures are invented. The supplied question sets are not used to train the model or index.

## Files

- `app.py` and `web/index.html`: local web interface, document upload/reset and API.
- `main.py`: command-line assistant.
- `rag/engine.py`: document parsing, retrieval, evidence and abstention.
- `rag/generation.py`: optional local model inference.
- `notes/`: original demo notes. `docs/create_demo_notes.py`: PDF corpus generator.
- `notebooks/`: sequential Colab notebook.
- `tests/`, `evaluate.py`, `results/`: tests, evaluation and recorded outputs.

## Limitations / next iteration

English retrieval only (character n-grams tolerate minor variations but are not multilingual semantic embeddings); text PDFs only: OCR is not implemented. No cross-session chat memory, context-aware follow-up, or production authentication. It can miss paraphrased questions, and the small model may add unsupported content. Next improvements: local multilingual sentence embeddings with a vector index, reranking, query rewriting, explicit citation verification and a larger independently authored evaluation.

Sources and tools: [scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [pypdf text extraction](https://pypdf.readthedocs.io/en/stable/user/extract-text.html), [SmolLM2-135M-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), [RAG paper](https://arxiv.org/abs/2005.11401).
