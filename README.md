# Emotion vectors in Marin 32B

Code for recreating the first half of Anthropic's [emotion concepts paper](https://transformer-circuits.pub/2026/emotions/index.html) on [Marin 32B](https://huggingface.co/marin-community/marin-32b-base), an open base model.

- [`PREREG.md`](PREREG.md): the tests and pass rules, written before the run, with deviations listed at the end
- [`RESULTS.md`](RESULTS.md): what happened, including the preference test, which failed

## Steps

| Script | What it does |
|---|---|
| `scripts/get_data.py` | Downloads the model, stories and other data |
| `scripts/convert_bf16.py` | Converts the model weights to bf16 |
| `scripts/extract_all.py` | Reads 9,600 stories and 1,200 neutral dialogues, and saves average activations |
| `scripts/probe.py` | Does the same for the smaller test sets |
| `scripts/phase12.py` | Builds the emotion vectors, picks the layer, and runs the recognition and geometry tests |
| `scripts/screen.py` | Looks for neurons that respond to one emotion |
| `scripts/steer.py` | Steers the model with the vectors and with small sets of neurons |
| `scripts/extras.py` | Scores single tokens and generates the steered text shown in the post; its output is in `results/extras.json` |
| `figures/token_figure.py`, `figures/umap_figure.py` | Draw the shaded story and the UMAP |
| `figures/figures.py` | Draws the other figures; numbers are copied from the run's logs, and the vector diagrams are illustrations |

## Running it

```
pip install -r requirements.txt
./run.sh
```

The original run used two 24 GB GPUs, with the layers that didn't fit kept in CPU memory (about 150 GB allowed). Reading the stories took about 40 minutes. Intermediate files are large, so allow a few hundred GB of disk. `extras.py` was run later, on a CPU, and isn't part of `run.sh`. To run it after the other steps:

```
python scripts/extras.py models/marin-32b-bf16 out/vectors.npz out/extract/manifest.parquet results/extras.json
python figures/token_figure.py results/extras.json
python figures/umap_figure.py out/vectors.npz
```

On the 20 stories it scores, every top emotion matched the original GPU run.

Set `W` to keep data, models and outputs somewhere other than this folder.

Some things aren't included here: most raw outputs, the exploratory web-text script (V6 in `PREREG.md`), and the tests of seven individual neurons, which used the runner in [marin-neuron-hunt](https://github.com/Station-House/marin-neuron-hunt). The scripts are the ones from the run, except that `get_data.py` and `run.sh` were put together afterwards from the commands used, and the default working folder was changed.

## Data

- Stories and neutral dialogues: [Gemotions](https://huggingface.co/dejanai/gemotions) by Dejan AI ([link attribution license](https://dejanmarketing.com/link-attribution/))
- Human-written comments: [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions)
- Neuron statistics: [Marin 32B neuron atlas](https://huggingface.co/datasets/Station-house/marin-32b-neuron-atlas)
