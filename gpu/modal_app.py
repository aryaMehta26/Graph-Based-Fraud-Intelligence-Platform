"""Modal wrappers for SFT training and vLLM evaluation of the v3 investigator (#48, #49, #50).

Nothing here runs unless you call it, and every GPU call needs --yes: without it the entrypoint
prints what it would run and a cost estimate, then stops.

One-time setup (free):
    modal secret create huggingface HF_TOKEN=<read/write token>      # never paste it into chat
    modal volume create aml-v3
    modal volume put aml-v3 artifacts/v3/sft/sft_train.jsonl /sft/sft_train.jsonl
    modal volume put aml-v3 artifacts/v3/sft/sft_val.jsonl   /sft/sft_val.jsonl
    modal volume put aml-v3 artifacts/v3/cases/val_cases.jsonl  /cases/val_cases.jsonl     # + _labels
    modal volume put aml-v3 artifacts/v3/cases/val_labels.jsonl /cases/val_labels.jsonl
    (test cases only on the day of the single final run, #50)

Plan only, free (plain Python, Modal is not contacted and no image is built):
    python gpu/modal_app.py --action smoke --model meta-llama/Llama-3.1-8B-Instruct

Runs (cost: GPU per second, billed only while a function runs; A100-80GB ~$2.50/h, H100 ~$3.95/h):
    modal run gpu/modal_app.py --action smoke --model meta-llama/Llama-3.1-8B-Instruct --yes      # ~20 steps + dev_mini
    modal run gpu/modal_app.py --action train --model meta-llama/Llama-3.1-8B-Instruct --run llama31-8b-v3 --gpu H100 --yes
    modal run gpu/modal_app.py --action eval  --model meta-llama/Llama-3.1-8B-Instruct --run llama31-8b-v3 --set dev --yes
    # score-dropout training set (build_sft_dropout.py), then evaluate with, and without, the score
    modal run gpu/modal_app.py --action train --model meta-llama/Llama-3.1-8B-Instruct --run llama31-8b-v3-dropout --data dropout --gpu H100 --yes
    modal run gpu/modal_app.py --action eval ... --run llama31-8b-v3-dropout --set dev --hides ";score;score+reasons" --gpu H100 --yes
    # shortcut test: same model, detector score (and reasons) hidden from the prompt, one server start
    modal run gpu/modal_app.py --action eval ... --set dev --hides "score;score+reasons" --yes

After every run check that nothing is left running (it should be empty):
    modal container list
    modal app stop <app id> --yes        # if a container is still listed

Results land on the volume (/vol/v3/results, /vol/v3/reports, /vol/adapters/<run>/train_meta.json).
Copy them back and log them to MLflow on the laptop (Modal does not reach the laptop's MLflow):
    modal volume get aml-v3 /v3 artifacts/v3/modal --force          (lands in artifacts/v3/modal/v3/)
    modal volume get aml-v3 /adapters/<run>/train_meta.json artifacts/v3/modal/adapters/<run>/ --force
    python scripts/v3/log_modal_results.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
APP = modal.App("aml-investigator-v3")
VOLUME = modal.Volume.from_name("aml-v3", create_if_missing=True)  # lazy: nothing is created until a run starts
HF_SECRET = modal.Secret.from_name("huggingface")
GPU_FOR = {"meta-llama/Llama-3.1-8B-Instruct": "A100-80GB", "google/gemma-4-31B-it": "H100"}  # instruction-tuned, Apache 2.0, not gated
# extra vLLM arguments per base model: Gemma 4 31B is served in fp8 (62 GB of bf16 weights would leave
# little room for 7k-token cases on one 80 GB GPU) with image inputs switched off
SERVE_EXTRA = {"google/gemma-4-31B-it": ["--quantization", "fp8", "--limit-mm-per-prompt", '{"image": 0}',
                                         "--max-num-seqs", "16"]}
PRICE_PER_HOUR = {"A100-80GB": 2.50, "H100": 3.95}
# hours per (action, gpu, model), measured: Llama 8B QLoRA 38 s/step on A100-80GB, 18.6 s/step on H100;
# Gemma 4 31B QLoRA 132 s/step on H100 (2 epochs = 270 steps ~ 10 h; 1 epoch ~ 5 h)
HOURS = {("train", "A100-80GB", "llama"): 2.9, ("train", "H100", "llama"): 1.7, ("train", "H100", "gemma"): 10.0,
         ("eval", "A100-80GB", "llama"): 0.3, ("eval", "H100", "llama"): 0.25, ("eval", "H100", "gemma"): 0.4,
         ("smoke", "A100-80GB", "llama"): 0.4, ("smoke", "H100", "llama"): 0.3, ("smoke", "H100", "gemma"): 1.1}

_code = lambda img: (img.add_local_dir(REPO / "gpu", "/root/gpu")
                     .add_local_dir(REPO / "src", "/root/src")
                     .add_local_dir(REPO / "scripts" / "v3", "/root/scripts/v3")
                     .add_local_dir(REPO / "data" / "v3", "/root/data/v3"))
TRAIN_IMAGE = _code(modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.5", "transformers>=4.46", "peft>=0.13", "accelerate>=1.1", "bitsandbytes>=0.44", "huggingface_hub",
    "mlflow-skinny", "numpy")
    # Gemma's 262k-token vocabulary makes the logits of a long case ~8 GB in one block; without expandable
    # segments the run hit OOM at step 25 with 16 GB reserved but fragmented.
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}))
VLLM_IMAGE = _code(modal.Image.debian_slim(python_version="3.11").pip_install(
    "vllm", "huggingface_hub", "numpy", "pandas", "pyarrow", "mlflow-skinny"))


def _stop(server: subprocess.Popen) -> None:
    """Stop vLLM and its engine-core child; a surviving child keeps the GPU container (and billing) alive."""
    import os
    import signal
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(server.pid, sig)
            server.wait(timeout=wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def _run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


@APP.function(image=TRAIN_IMAGE, gpu="A100-80GB", volumes={"/vol": VOLUME}, secrets=[HF_SECRET], timeout=10 * 3600,
              scaledown_window=10)  # release the GPU 10 s after the call returns
def train(model: str, run: str, epochs: float = 2.0, max_steps: int = -1, max_seq: int = 12288, limit: int = 0,
          data: str = "") -> dict:
    """data: '' for sft_{train,val}.jsonl, or a suffix such as 'dropout' for sft_{train,val}_dropout.jsonl."""
    out = f"/vol/adapters/{run}"
    tag = f"_{data}" if data else ""
    cmd = [sys.executable, "/root/gpu/train_sft.py", "--model", model, "--train", f"/vol/sft/sft_train{tag}.jsonl",
           "--val", f"/vol/sft/sft_val{tag}.jsonl", "--out", out, "--epochs", str(epochs), "--max-steps", str(max_steps),
           "--max-seq", str(max_seq)]
    if limit:
        cmd += ["--limit", str(limit)]
    _run(cmd)
    VOLUME.commit()
    return json.loads(Path(out, "train_meta.json").read_text())


@APP.function(image=VLLM_IMAGE, gpu="A100-80GB", volumes={"/vol": VOLUME}, secrets=[HF_SECRET], timeout=4 * 3600,
              scaledown_window=10)
def evaluate(model: str, run: str, eval_set: str = "dev_mini", final_test_run: bool = False, max_len: int = 16384,
             hides: str = "") -> str:
    """Serve base (+ adapter) with vLLM and run scripts/v3/evaluate.py against it, once per entry of
    hides (';'-separated, '' = full case), all on one server start."""
    adapter = f"/vol/adapters/{run}" if run and run != "base" else ""
    serve = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", "8000",
             "--max-model-len", str(max_len), "--served-model-name", "base"] + SERVE_EXTRA.get(model, [])
    if adapter:
        serve += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"aml={adapter}"]
    server = subprocess.Popen(serve, start_new_session=True)  # own process group: stop vLLM and its engine together
    import urllib.request
    for _ in range(180):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2)
            break
        except Exception:
            time.sleep(5)
    else:
        _stop(server)
        raise RuntimeError("vLLM did not start")
    try:
        for hide in hides.split(";") if hides else [""]:
            name = f"{run or 'base'}_{eval_set}" + (f"_hide-{hide.replace('+', '-')}" if hide else "")
            cmd = [sys.executable, "/root/scripts/v3/evaluate.py", "--set", eval_set, "--investigator", "backend",
                   "--backend", f"openai:http://127.0.0.1:8000/v1,model={'aml' if adapter else 'base'}",
                   "--name", name, "--cases", "/vol/cases", "--out", "/vol/v3", "--workers", "24"]
            if hide:
                cmd += ["--hide", hide]
            if final_test_run:  # frozen test results go to their own file, never into dev_runs.json
                cmd += ["--final-test-run", "--results", "final_v3.json"]
            _run(cmd)
    finally:
        _stop(server)
    VOLUME.commit()
    return Path("/vol/v3/results/" + ("final_v3.json" if final_test_run else "dev_runs.json")).read_text()


# ---------------------------------------------------------------- live server for the dashboard (#51)
# One vLLM server answers both: model "aml" (base + final adapter) writes reports, model "base" answers analyst
# questions. Billed only while a container is up; it shuts down 5 minutes after the last request.
#   modal secret create aml-api VLLM_API_KEY=<random>         (the dashboard sends it as a Bearer token)
#   modal deploy gpu/modal_app.py::APP                        (prints the URL; nothing runs until a request)
#   modal app stop aml-investigator-v3                        (stop serving)
SERVE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SERVE_ADAPTER = "llama31-8b-v3-dropout"


@APP.function(image=VLLM_IMAGE, gpu="L40S", volumes={"/vol": VOLUME},
              secrets=[HF_SECRET, modal.Secret.from_name("aml-api")], timeout=24 * 3600, scaledown_window=300,
              max_containers=1)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=900)
def serve():
    import os
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", SERVE_MODEL, "--port", "8000",
           "--host", "0.0.0.0", "--served-model-name", "base", "--max-model-len", "16384",
           "--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"aml=/vol/adapters/{SERVE_ADAPTER}",
           "--api-key", os.environ["VLLM_API_KEY"]]
    subprocess.Popen(cmd, env={**os.environ, "HF_HOME": "/vol/hf"})  # base weights cached on the volume after the first start


def plan(action: str, model: str, run: str, eval_set: str, gpu: str = "") -> dict:
    gpu = gpu or GPU_FOR.get(model, "A100-80GB")
    family = "gemma" if "gemma" in model.lower() else "llama"
    hours = HOURS.get((action, gpu, family), 1.0)
    return {"action": action, "model": model, "gpu": gpu, "run": run or ("smoke-" + model.split("/")[-1].lower()),
            "eval_set": eval_set,
            "estimate": f"~{hours:.1f} h on {gpu}, about ${hours * PRICE_PER_HOUR[gpu]:.0f} (+CPU/memory)"}


@APP.local_entrypoint()
def main(action: str = "smoke", model: str = "meta-llama/Llama-3.1-8B-Instruct", run: str = "",
         set: str = "dev_mini", epochs: float = 2.0, yes: bool = False, final_test_run: bool = False, gpu: str = "",
         hides: str = "", data: str = ""):
    p = plan(action, model, run, set, gpu)
    gpu, run = p["gpu"], p["run"]
    print(json.dumps(p, indent=1))
    if set == "test" and not final_test_run:
        raise SystemExit("the test set is frozen: only the single final run (#50) passes --final-test-run")
    if not yes:
        print("dry plan only: add --yes to start the GPU")
        return
    if action == "smoke":
        meta = train.with_options(gpu=gpu).remote(model, run, max_steps=20, limit=64, data=data)
        print("train:", {k: meta.get(k) for k in ("train_loss", "eval_loss", "global_steps", "seconds")})
        print(evaluate.with_options(gpu=gpu).remote(model, run, "dev_mini")[:2000])
    elif action == "train":
        meta = train.with_options(gpu=gpu).remote(model, run, epochs=epochs, data=data)
        print("train:", {k: meta.get(k) for k in ("train_loss", "eval_loss", "global_steps", "seconds")})
    elif action == "eval":
        print(evaluate.with_options(gpu=gpu).remote(model, run, set, final_test_run, hides=hides)[:2000])
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":  # free plan printer: python gpu/modal_app.py --action train --model ...
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", default="smoke")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--run", default="")
    ap.add_argument("--set", default="dev_mini")
    ap.add_argument("--gpu", default="", help="override the GPU (A100-80GB or H100)")
    a = ap.parse_args()
    print(json.dumps(plan(a.action, a.model, a.run, a.set, a.gpu), indent=1))
    print("plan only; nothing was sent to Modal")
