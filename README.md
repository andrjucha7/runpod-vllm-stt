# runpod-vllm-stt

Two GPU images for running the LLM and speech-to-text parts of a Swiss German voice agent on your own GPUs (built for RunPod), instead of paying per-request APIs.

| Image | What it serves | Built from |
|---|---|---|
| `ghcr.io/andrjucha7/runpod-vllm` | Any Hugging Face chat model through vLLM's OpenAI-compatible API on port 8000 | `vllm/Dockerfile.llm` (base `vllm/vllm-openai:v0.25.1`) |
| STT image (`stt/`) | Swiss German speech-to-text, OpenAI-style `POST /v1/audio/transcriptions` on port 8000 | `stt/Dockerfile.stt` (CUDA 12.8 + cuDNN 9, faster-whisper) |

GitHub Actions build both and push them to GHCR (`.github/workflows/`).

## Why it exists

It is the self-hosted inference layer behind my Swiss German LiveKit voice agent, the predecessor of [Switela](https://github.com/andrjucha7/switela-showcase). The goal was a fully self-hosted STT → LLM → TTS pipeline, with commercially usable licenses and no per-usage fees, that answers in under 800 ms.

## Key decisions

- **Convert the Swiss German Whisper model at build time.** [`Flurin17/whisper-large-v3-turbo-swiss-german`](https://huggingface.co/Flurin17/whisper-large-v3-turbo-swiss-german) ships transformers weights, but faster-whisper only loads CTranslate2. The first rollout failed on exactly this. A two-stage Dockerfile now converts the model in a CPU-only stage (the converter never runs the model, so no CUDA wheel) and bakes it into the runtime image: no download or conversion at boot.
- **Decode Swiss German as German.** Whisper has no `gsw` token; Swiss German fine-tunes decode as `de` (`WHISPER_LANGUAGE`, set empty to auto-detect).
- **Stay on CUDA 12 + cuDNN 9.** CTranslate2 ≥ 4.5 needs cuDNN 9 and has no CUDA 13 build.
- **supervisord in both images.** A crashing server restarts inside the pod, and both log to stdout for RunPod's log view.
- **Leave room on the GPU.** `VLLM_GPU_MEM_UTIL` is set by the pod; in my setup it was 0.70, not 0.90, so Whisper and the TTS could share one 48 GB GPU.
- **Safe uploads.** The STT server never builds file paths from the client's file name.

## What the measurements showed

Measured on RunPod in August 2026, with the agent in [switela-showcase/example-agent](https://github.com/andrjucha7/switela-showcase):

- **Put all three services in one datacenter.** LLM in Romania and STT in Iceland cost about 40–60 ms of round-trip time on every turn. One 48 GB L40S in the Netherlands (about 650 km from Zurich) runs all three.
- **Warm turns: 549–772 ms** from the LLM to the first agent audio (STT and end-of-speech detection not included), with TTS on the GPU.
- Details and tables: [switela-showcase/docs/latency.md](https://github.com/andrjucha7/switela-showcase/blob/main/docs/latency.md).

## Run it

LLM:

    docker run --gpus all -p 8000:8000 \
      -e VLLM_MODEL=swiss-ai/Apertus-8B-Instruct-2509 \
      -e VLLM_GPU_MEM_UTIL=0.70 -e VLLM_MAX_MODEL_LEN=8192 \
      ghcr.io/andrjucha7/runpod-vllm:latest

STT (build it locally, or pull the image the STT workflow pushed):

    docker build -f stt/Dockerfile.stt -t runpod-stt stt/
    docker run --gpus all -p 8000:8000 runpod-stt
    curl -F file=@sample.wav http://localhost:8000/v1/audio/transcriptions

Health checks: `GET /health` (process up) and `GET /ready` (model loaded, else 503).

| Variable | Default | Image |
|---|---|---|
| `VLLM_MODEL`, `VLLM_GPU_MEM_UTIL`, `VLLM_MAX_MODEL_LEN` | none, set them on the pod | vLLM |
| `WHISPER_MODEL` | `/models/stt` (the baked-in model) | STT |
| `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE` | `cuda`, `float16` | STT |
| `WHISPER_LANGUAGE` | `de` | STT |
| `HF_MODEL`, `CT2_QUANT` (build args) | the Flurin17 model, `float16` | STT |

## Stack

vLLM, faster-whisper / CTranslate2, FastAPI, supervisord, Docker, GitHub Actions, GHCR, RunPod.

TODO(Andrej): confirm the GHCR image names and tags in the README match what the workflows push, and whether the images are public on GHCR.
