# Rolecraft

A job application assistant that searches selected public employer boards and tracks opportunities in the browser. Its AI workspace offers a quick retrieval pipeline and a bounded tool-using assistant that searches the supplied resume and job description. It does not submit applications.

## Run locally

Install Python 3.12 and run:

```powershell
pip install -r requirements.txt
$env:LLM_BASE_URL = 'http://127.0.0.1:3001/v1'
$env:LLM_API_KEY = 'YOUR_FREELLMAPI_UNIFIED_KEY'
$env:LLM_MODEL = 'gemini-3.1-flash-lite'
$env:APP_ACCESS_TOKEN = 'CHOOSE_A_LONG_RANDOM_PASSWORD'
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Enter the unified key in your terminal environment, not in a source file. Requests send the provided resume and posting to your configured model provider. `/health` reports readiness and `/metrics` exposes request counts and latency.

For Gemini on a hosted service, set `LLM_BASE_URL` to `https://generativelanguage.googleapis.com/v1beta/openai`, set `LLM_MODEL` to an available Gemini model, and store `LLM_API_KEY` and a separate strong `APP_ACCESS_TOKEN` in the hosting service's secret settings. Enter the access password in the app; it stays in the current page rather than browser storage. A localhost gateway on your own computer cannot be reached from Render. The browser tracker is local to one browser and can be lost if browser storage is cleared. Export a private JSON backup and import it on another device to transfer opportunities; this is manual, not automatic sync. Job search covers only the named boards; results may be incomplete and update dates are not necessarily posting dates.

The tool-using mode makes at most four model rounds and restricts the tool to searching the two supplied documents. It returns the tool trace and flags unknown citation IDs. It warns if both sources were not searched. Quick mode uses BM25-style lexical ranking. Both modes use an additional model call to review the draft against retrieved evidence. This increases response time and model usage; it can still miss unsupported claims. These checks do not prove that citations support claims or prevent all prompt injection. No account system or cross-device persistence is provided. The shared access password and in-memory 30-request-per-minute limit are basic single-instance protections, not a substitute for production identity, distributed rate limiting, and abuse monitoring.

## Checks and evaluation

Run `python -m unittest -v` and `python evaluate.py`. The latter is a three-case synthetic retrieval smoke test, not a benchmark of answer quality, citation support, or prompt injection resistance. The `/metrics` endpoint records request totals and latency; it does not evaluate user outcomes. The small `finetune/train-demo.jsonl` and `finetune/heldout-demo.jsonl` files are fictional examples for pipeline testing, not real user data.

A local CPU run of the demo fine-tuned Qwen2.5-0.5B-Instruct for two epochs on eight synthetic examples. On four separate synthetic examples, both the base model and adapter scored 4/4 on a simple keyword check and 0/4 on citation checks. This is a pipeline demonstration, not evidence of improved quality. Reproduce with `python finetune/train.py --data finetune/train-demo.jsonl --output finetune/output` followed by `python finetune/compare.py --adapter finetune/output`; outputs may vary. The adapter is not used by the live Gemini app.

## Fine-tuning experiment

`finetune/train.py` trains a LoRA adapter for Qwen2.5-0.5B-Instruct on your own JSONL examples. Each line requires `prompt` and `response` strings. Use consented, anonymized examples and separate held-out evaluation data. Install `finetune/requirements.txt`, then run:

```powershell
python finetune/train.py --data path/to/train.jsonl --output finetune/output
```

This produces an adapter, not a hosted endpoint. Compare its outputs against the base model on held-out cases before using it. Training downloads a model and can require substantial memory and time.

## Container

Build with `docker build -t job-assistant .`. Run with the appropriate `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` environment variables. A container needs a reachable gateway address, such as `host.docker.internal` for a gateway on the host. Protect the endpoint before exposing it publicly.

## Current boundaries

Retrieval is lexical and in memory, and citation validation checks IDs rather than whether cited text supports a claim. The application has no individual user accounts or durable storage. The fine-tuning adapter is not integrated into serving. No model accuracy result is claimed.



## License

Original project code is available under the [MIT License](LICENSE). The license covers the project code. Artwork, external model weights, job listings and user-supplied documents are outside its scope.
