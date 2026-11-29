# Job Application Assistant

A job application assistant that searches a small curated set of public employer boards, tracks opportunities in the browser, and retrieves excerpts from a resume and job posting for an OpenAI-compatible model. The current AI workflow is a fixed retrieval and analysis pipeline. It does not submit applications.

## Run locally

Install Python 3.12 and run:

```powershell
pip install -r requirements.txt
$env:LLM_BASE_URL = 'http://127.0.0.1:3001/v1'
$env:LLM_API_KEY = 'YOUR_FREELLMAPI_UNIFIED_KEY'
$env:LLM_MODEL = 'gemini-3.1-flash-lite'
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Enter the unified key in your terminal environment, not in a source file. Requests send the provided resume and posting to your configured model provider. `/health` reports readiness and `/metrics` exposes request counts and latency.

For a hosted service, use a cloud-reachable provider URL and store the API key in the hosting service's secret settings. A localhost gateway on your own computer cannot be reached from Render. The browser tracker is local to one browser and can be lost if browser storage is cleared. Job search covers only the named boards; results may be incomplete and update dates are not necessarily posting dates.

## Checks and evaluation

Run `python -m unittest -v` and `python evaluate.py`. The latter is a three-case synthetic retrieval smoke test, not a benchmark of answer quality, citation support, or prompt injection resistance. The `/metrics` endpoint records request totals and latency; it does not evaluate user outcomes. No fine-tuning run or model comparison is claimed.

## Fine-tuning experiment

`finetune/train.py` trains a LoRA adapter for Qwen2.5-0.5B-Instruct on your own JSONL examples. Each line requires `prompt` and `response` strings. Use consented, anonymized examples and separate held-out evaluation data. Install `finetune/requirements.txt`, then run:

```powershell
python finetune/train.py --data path/to/train.jsonl --output finetune/output
```

This produces an adapter, not a hosted endpoint. Compare its outputs against the base model on held-out cases before using it. Training downloads a model and can require substantial memory and time.

## Container

Build with `docker build -t job-assistant .`. Run with the appropriate `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` environment variables. A container needs a reachable gateway address, such as `host.docker.internal` for a gateway on the host. Protect the endpoint before exposing it publicly.

## Current boundaries

Retrieval is lexical and in memory, and citation validation checks IDs rather than whether cited text supports a claim. The application has no user authentication or persistent storage. The fixed workflow does not yet include a tool-using agent, and the fine-tuning adapter is not integrated into serving. No model accuracy or deployment result is claimed.
