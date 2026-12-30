# Two-minute portfolio demonstration

The [real browser demo workflow](../.github/workflows/demo.yml) launches the actual application against PostgreSQL/pgvector, Redis, and Ollama Gemma 3, ingests six synthetic PDFs, and records Chromium interactions. The recording is captioned and trimmed to a two-minute presentation without fabricating responses; playback may be time-adjusted and the final frame held to fit the duration. There is no generated narration or music. Raw browser capture, screenshots, browser assertions and rendering metadata are retained as temporary workflow artifacts.

## Live walkthrough and narration prompts

| Scene | Actual action | Narration |
|---|---|---|
| Intro | Open DocuMind AI | “DocuMind AI is a local-first document intelligence platform for source-cited question answering.” |
| Ingestion | Upload the six synthetic PDF fixtures | “PyMuPDF extracts the pages, and MiniLM embeddings and full-text indexes are stored in PostgreSQL with pgvector.” |
| Hybrid retrieval | Ask: **Who authorizes international trips and how much is allowed per domestic hotel night?** | “We combine lexical and semantic rankings using reciprocal rank fusion, then rerank with a cross-encoder and generate with Gemma 3.” |
| Evidence | Expand Evidence and sources and open Travel.pdf page 2 | “The answer provides exact filename-page references. I can jump to the evidence to inspect the original text.” |
| Redis | Start a new chat within the same upload session and repeat the question | “A repeat retrieval request uses a corpus-specific ranking cache, while generation and citation validation still run.” |
| Abstention | Ask: **What is the office parking fee?** | “The information is absent, so the system abstains rather than guessing.” |
| Evaluation | Present the benchmark and test results | “All 25 tests passed. The 12-question synthetic benchmark achieved 100% Recall@3 and two correct abstentions. This is a small test corpus, not production accuracy.” |

## Run the same recording locally

Configure PostgreSQL and Redis and start Ollama and Streamlit as shown in the README. Then install Playwright and Chromium.

```bash
pip install playwright
playwright install chromium
python -m evaluation.run --pdf-pipeline --fixture-dir demo-output/sample-pdfs --k 3
python demo/record.py --fixtures demo-output/sample-pdfs --output demo-output
python demo/render_video.py demo-output
```

The final file is `demo-output/DocuMind_AI_Demo.mp4`. FFmpeg with libass/subtitle support and ffprobe are required for caption rendering. On Windows, run the same commands in the configured Python environment. Keep the video private if substituting real or sensitive documents; the supplied demo uses synthetic policies only.
