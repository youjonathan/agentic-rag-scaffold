"""Serve Qwen3-8B on a rented cloud GPU (Modal) behind an OpenAI-compatible address.

The demo's free model is `qwen3:8b` on Ollama, which needs more memory than a small laptop has.
This file runs the same model family (`Qwen/Qwen3-8B` from Hugging Face) with vLLM, an
inference server that speaks the OpenAI chat format, on one Modal GPU. The repo's
`openai_compatible` connector then talks to it like any other server: nothing in `src/`
changes. `corpora/demo/corpus.modal.toml` is the demo setup pointed at this server.

Deploy (needs `modal setup` once, and a Modal Secret named `modal-llm-api-key` that holds
`MODAL_LLM_API_KEY`; see README "Run the free model on a cloud GPU (Modal)"):
    modal deploy deploy/modal_vllm.py
Stop (the app stays defined; remove it with `modal app stop` to delete the URL):
    modal app stop agentic-rag-qwen3

Cost, and why it scales to zero: Modal bills a GPU per second while a container exists, an
L4 is about $0.80 an hour. Nothing runs between requests: the container starts on the first
request (a cold start of a few minutes: boot, load the weights from the Volume, start vLLM)
and stops after `SCALEDOWN_SECONDS` without a request. At most one container ever runs, so
the bill has a ceiling of one GPU.

The endpoint is a public URL, so vLLM refuses any request without the key in
`MODAL_LLM_API_KEY` (sent as `Authorization: Bearer <key>`).
"""

import os
import subprocess

import modal

APP_NAME = "agentic-rag-qwen3"
MODEL = "Qwen/Qwen3-8B"
# The name clients put in `model`. Same as the Hugging Face id, so the setup file reads plainly.
SERVED_NAME = MODEL

# L4 (24 GB): the bf16 weights take 16.4 GB; at 90% of the card that leaves about 4 GB for the
# attention cache, roughly 27,000 tokens (Qwen3-8B stores about 147 KB per token). The demo's
# longest request is ten 350-token passages plus the question and a short history, well under
# 16,384, so that is the context limit. L4 is the cheapest card that fits, but Modal often has
# none free, so a request would wait for ever; the list lets Modal use the next card that is
# free: A10 (also 24 GB, a little dearer), then L40S (48 GB, about $1.95 an hour, still far
# under the monthly credit for casual use).
GPU = ["L4", "A10", "L40S"]
MAX_MODEL_LEN = 16384

SCALEDOWN_SECONDS = 5 * 60  # idle time before the container stops and billing ends
REQUEST_TIMEOUT_SECONDS = 5 * 60  # one request may not run longer than this
PORT = 8000

# Versions pinned so a redeploy builds the same server.
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

# Volumes keep the downloaded weights and vLLM's compiled kernels between container starts, so
# a restart does not download 16 GB again.
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu=GPU,
    max_containers=1,  # never more than one GPU at a time
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=REQUEST_TIMEOUT_SECONDS,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("modal-llm-api-key")],  # provides MODAL_LLM_API_KEY
)
@modal.concurrent(max_inputs=8)  # requests one container handles at once
@modal.web_server(port=PORT, startup_timeout=10 * 60)
def serve():
    """Start vLLM; Modal forwards HTTPS requests to it on `PORT`."""
    cmd = [
        "vllm", "serve", MODEL,
        "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.90",
        # Tool calling, which the answer loop needs. Qwen3 writes tool calls in the Hermes format.
        "--enable-auto-tool-choice",
        "--tool-call-parser", "hermes",
        # Thinking goes to a separate `reasoning` field instead of the reply text.
        "--reasoning-parser", "qwen3",
    ]
    # The key reaches vLLM through its environment, not the command line, so it is never in a
    # process listing.
    env = {**os.environ, "VLLM_API_KEY": os.environ["MODAL_LLM_API_KEY"]}
    subprocess.Popen(cmd, env=env)
