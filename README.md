# Prompt Enhancer

A Gradio web app that rewrites a rough prompt into a clearer, more specific one (short, medium or long).

WPI DS/CS553 (MLOps), Group 25, Case Study 4: the app runs as a single Docker container on **GCP Cloud Run**, **Azure Container Apps** and **AWS ECS**.

## Live deployments

| Cloud | Service | URL |
|---|---|---|
| GCP | Cloud Run (`us-central1`) | https://g25-prompt-enhancer-447080352026.us-central1.run.app |
| Azure | Container Apps (`northcentralus`) | https://g25-prompt-enhancer.delightfulrock-549cf274.northcentralus.azurecontainerapps.io |
| AWS | ECS Express Mode on Fargate (`us-east-1`) | https://g2-141ff8de6b2a4abeb5b15f7ebe2dfe48.ecs.us-east-1.on.aws |

All three run the public image `docker.io/vickinez077/g25-prompt-enhancer:cs4` as a single instance, with API keys injected from each cloud's secret store (Secret Manager, Container Apps secrets, SSM Parameter Store). Cloud Run and Container Apps scale to zero when idle; ECS has no scale-to-zero, so the AWS service runs only for testing and grading.

## How it works

```
Browser ─▶ Cloud Run / Container Apps / ECS ─▶ Gradio app ─┬─▶ Google Gemini API
                                                            ├─▶ OpenRouter API
                                                            └─▶ Vertex AI (Google Cloud)
```

- You pick a backend in the UI (Gemini by default).
- **Failover:** if it fails (rate limit, timeout, bad key), the app tries the others, in the order Gemini → OpenRouter → Vertex AI. Each attempt is shown under the result.
- Gemini and Vertex AI can each have several models, tried in order before moving to the next backend.
- **Vertex AI** (extra credit) authenticates with a Google identity instead of an API key. Cloud Run uses its own service account, so no key is stored at all. Azure and AWS use a least-privilege service-account key from their secret stores (`VERTEX_SA_KEY_JSON`).

## Run locally

Needs [uv](https://docs.astral.sh/uv/) and Python 3.10–3.12.

```bash
uv sync                          # install dependencies
cp .env.example .env             # add your API keys and model ids
uv run prompt-enhancer           # http://localhost:7860
```

```bash
uv run pytest                                # unit tests (no network)
uv run python scripts/smoke_test.py          # call each configured backend once
```

## Run with Docker

```bash
docker buildx build --platform linux/amd64 -t prompt-enhancer:latest --load .
docker run --rm -p 7860:7860 --env-file .env prompt-enhancer:latest                 # Azure / AWS style
docker run --rm -e PORT=8080 -p 8080:8080 --env-file .env prompt-enhancer:latest    # Cloud Run style
```

The image contains no keys (`.dockerignore` excludes `.env*`); they are passed at run time.

## Environment variables

Read from the environment (locally from `.env`). A backend without its key/model is skipped with a warning; the app still starts.

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (none) | Google AI Studio key |
| `GEMINI_MODEL` | (none) | Model id, or a comma-separated list tried in order |
| `GEMINI_REASONING_EFFORT` | `low` | `none` / `minimal` / `low` / `medium` / `high`; blank omits it |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta` | Gemini REST endpoint |
| `OPENROUTER_API_KEY` | (none) | OpenRouter key |
| `OPENROUTER_MODEL` | (none) | Any OpenRouter model id |
| `OPENROUTER_REASONING_EFFORT` | `none` | Sent as `reasoning.effort`; blank omits it |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter endpoint |
| `VERTEX_PROJECT` | (none) | Google Cloud project for Vertex AI |
| `VERTEX_MODEL` | (none) | Model id, or a comma-separated list tried in order |
| `VERTEX_THINKING_LEVEL` | `minimal` | `minimal` / `low` / `medium` / `high`; blank omits it |
| `VERTEX_LOCATION` | `global` | `global` or a region such as `us-central1` |
| `VERTEX_SA_KEY_JSON` | (none) | Service-account key JSON (secret) for clouds outside GCP. Blank = Application Default Credentials |
| `API_TIMEOUT_S` | `20` | Timeout per backend call, in seconds |
| `MAX_OUTPUT_TOKENS` | `1024` | Cost guard: max output tokens per request |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `7860` | Listen port (Cloud Run injects `8080`) |
| `LOG_LEVEL` | `INFO` | Python log level |

## CI/CD: GitHub Actions → Cloud Run

`.github/workflows/deploy-cloudrun.yml` runs on every push to `main` that changes the app, or from **Run workflow**:

1. **Test:** `uv sync --locked` and `uv run pytest`.
2. **Build and push:** a `linux/amd64` image to Docker Hub, tagged `sha-<commit>`, `cs4` and `latest`.
3. **Deploy:** logs in to GCP with Workload Identity Federation (no stored GCP key, trusted for this repository only), deploys the `sha-…` image to Cloud Run, and checks for HTTP 200.

Only the image changes on deploy; secrets, env vars and scaling stay as configured in GCP. Cloud Run pulls through an Artifact Registry remote repository that proxies Docker Hub, because Google's Docker Hub mirror didn't serve newly pushed tags.

## Changes from Case Study 3

CS3 ran the app with a local CPU model, Prometheus, Grafana, nginx and ngrok on a class VM via Docker Compose. CS4 deploys only the API-based product to managed platforms:

- **Local model removed** (`torch`, `transformers`, the Qwen backend): a much smaller image that starts faster, which matters for scale-to-zero.
- **One process, one port.** The metrics exporters and their extra ports are gone; each cloud provides HTTPS, a public URL, logs and metrics.
- **Port from `PORT`**, binding `0.0.0.0`, because Cloud Run injects `PORT=8080`.
- **Secrets only from the environment**, never in the image or the logs. A missing key disables one backend instead of crashing the app.
- **Cost guards:** `MAX_OUTPUT_TOKENS`, `API_TIMEOUT_S`, and a single instance on every cloud.
- **Logs to stdout:** one line per attempt (`failover from=… to=… reason=…`, `served backend=…`), with prompt lengths only.
- **Non-root container**, built for `linux/amd64`.
- **Vertex AI backend** (extra credit), added as a third backend.

## Project layout

```
src/prompt_enhancer/
  app.py           Gradio UI and entry point
  router.py        backend order and failover
  backends/        Gemini (REST), OpenRouter (OpenAI-compatible), Vertex AI (REST + google-auth)
  prompts.py       system prompt, length presets, output cleanup
  config.py        settings from environment / .env
tests/             unit tests
scripts/           smoke test for the configured backends
Dockerfile         app image (Python 3.12 slim + uv, non-root)
.github/workflows/ CI/CD to Cloud Run
```
