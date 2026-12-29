"""Download the model, the stories, the human-written comments and the neuron statistics."""
import os
import shutil

from huggingface_hub import hf_hub_download, snapshot_download

from common import REPO, REV, W

os.makedirs(f"{W}/data", exist_ok=True)

# Stories and neutral dialogues
for f in ["data/stories.db", "data/neutral.db"]:
    hf_hub_download("dejanai/gemotions", f, local_dir=f"{W}/data/gemotions")

# Reddit comments labelled with emotions by people
hf_hub_download("google-research-datasets/go_emotions", "simplified/train-00000-of-00001.parquet",
                repo_type="dataset", local_dir=f"{W}/data/go_emotions")

# Per-neuron activation scales, used to decide how hard to push a neuron
p = hf_hub_download("Station-house/marin-32b-neuron-atlas", "pilot/fineweb-10m-sparse/summaries/pole_stats.parquet",
                    repo_type="dataset")
shutil.copyfile(p, f"{W}/data/pole_stats.parquet")

# Marin 32B weights (large)
snapshot_download(REPO, revision=REV)
