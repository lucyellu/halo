"""Upload the merged Nemotron GRPO checkpoint from the `halo-runs` Modal volume to a public Hugging Face repo.

CPU only. Replaces NVIDIA's copied README.md with competition/drafts/MODEL_CARD.md.

    modal run --detach competition/modal_upload_nemotron.py
"""

from pathlib import Path

import modal

REPO_ID = "lucy143/nemotron-3.5-lightning-sepsis-veto"
SRC = "/mnt/halo/nemotron-veto/merged-grpo-wc3-r1"

image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub[hf_xet]>=0.34")
app = modal.App("halo-nemotron-upload", image=image)
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(cpu=4, memory=8192, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("hf-secret")], timeout=90 * 60)
def upload(card: str) -> dict:
    import os

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    api.create_repo(REPO_ID, repo_type="model", private=False, exist_ok=True)
    skip = {"README.md", "accuracy_plot.png", "agentic_coding_benchmarks.png"}
    files = sorted(p.name for p in Path(SRC).iterdir() if p.is_file() and p.name not in skip)
    api.upload_folder(
        repo_id=REPO_ID,
        folder_path=SRC,
        allow_patterns=files,
        commit_message="Upload merged Halo SFT + offline GRPO checkpoint (grpo-wc3-r1)",
    )
    api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=REPO_ID,
                    commit_message="Model card")
    info = api.model_info(REPO_ID, files_metadata=True)
    return {"repo": REPO_ID, "sha": info.sha, "files": len(info.siblings),
            "gb": round(sum((s.size or 0) for s in info.siblings) / 1e9, 2)}


@app.local_entrypoint()
def main():
    card = (Path(__file__).parent / "drafts" / "MODEL_CARD.md").read_text(encoding="utf-8")
    print(upload.remote(card))


DATASET_ID = "lucy143/halo-nemotron-sepsis-veto-training"


@app.function(cpu=2, memory=8192, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("hf-secret")], timeout=30 * 60)
def upload_dataset(card: str) -> dict:
    import os
    import tarfile

    from huggingface_hub import CommitOperationAdd, HfApi

    exp = Path("/mnt/halo/nemotron-veto")
    data = Path("/mnt/halo/port-veto/data")
    adapter = exp / "sft-bal" / "ckpt" / "checkpoint-150"
    grpo = exp / "grpo-wc3-r1"
    files = {
        "sft-train-bal.jsonl": data / "sft-train-bal.jsonl",
        "sft-val.jsonl": data / "sft-val.jsonl",
        "grpo-prompts.jsonl": data / "grpo-prompts.jsonl",
        "wc3-scored-groups.jsonl": grpo / "groups.jsonl",
        "sft-adapter/adapter_config.json": adapter / "adapter_config.json",
        "sft-adapter/adapter_model.safetensors": adapter / "adapter_model.safetensors",
    }
    tar_path = Path("/tmp/trajectories.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        for path in (grpo / "raw_groups.jsonl", grpo / "raw_groups.jsonl.stats.json", grpo / "wc-details.jsonl",
                     grpo / "wc-stats.json", grpo / "grpo.yaml", grpo / "train.log", grpo / "rollout.log",
                     exp / "sft-bal" / "sft.yaml", exp / "sft-bal" / "train.log"):
            tar.add(path, arcname=f"{path.parent.name}/{path.name}")
    files["trajectories.tar.gz"] = tar_path
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    api.create_repo(DATASET_ID, repo_type="dataset", private=False, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in files.items()]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8")))
    info = api.create_commit(DATASET_ID, ops, repo_type="dataset", commit_message="Nemotron sepsis veto training data")
    return {"repo": DATASET_ID, "commit": info.oid, "files": sorted(files)}


@app.local_entrypoint()
def dataset():
    card = (Path(__file__).parent / "drafts" / "DATASET_CARD.md").read_text(encoding="utf-8")
    print(upload_dataset.remote(card))
