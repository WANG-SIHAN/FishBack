# FishBack

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2605.17231-b31b1b?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2605.17231)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f6feb?style=flat-square)](https://aaai.org/conference/aaai/aaai-27/)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab?style=flat-square&logo=python&logoColor=white)
[![Paper license](https://img.shields.io/badge/Paper_license-CC_BY_4.0-2ea44f?style=flat-square)](https://creativecommons.org/licenses/by/4.0/)

**Pullback Fisher Geometry for Optimal Activation Steering in Transformers**

Code for our AAAI 2027 paper. FishBack steers intermediate activations using the
Fisher geometry induced by the model's output distribution.

The repository includes experiment code, concept pairs, fixed input contexts,
and paper figures.

## Setup

Use Python 3.10. The main experiments use PyTorch 2.7.1 and Transformers 4.52.4:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`. Install the PyTorch build
appropriate for your CUDA driver. Download model weights separately and pass a
local model directory to the commands below.

The Qwen fidelity and timing experiments use PyTorch 2.11.0 and Transformers
4.52.4. Set up a separate environment with `requirements-supplementary.txt`.
The Qwen metric-ladder runner uses Transformers 4.57.3; install
`src/metric_ladder/qwen3/requirements_qwen3.txt` in its own environment.

## Run experiments

Run commands from the repository root. `run_paper.py` reads the settings in
`configs/paper_runs.json` and calls the model-specific runners. Add `--dry-run`
to inspect the full command. Outputs go to `runs/` by default.

```bash
# Main steering comparisons
python scripts/run_paper.py gpt2  --model-name /path/to/gpt2
python scripts/run_paper.py llama --model-name /path/to/Meta-Llama-3-8B
python scripts/run_paper.py qwen3 --model-name /path/to/Qwen3-8B

# Synthetic study and exact GPT-2 geometry
python scripts/run_paper.py toy
python scripts/run_paper.py geometry --model-name /path/to/gpt2

# Metric ladder: I, output Fisher H, and pullback Fisher J^T H J
python scripts/run_paper.py ladder-gpt2  --model-name /path/to/gpt2
python scripts/run_paper.py ladder-llama --model-name /path/to/Meta-Llama-3-8B
python scripts/run_paper.py ladder-qwen3 --model-name /path/to/Qwen3-8B
```

The fixed evaluation inputs contain 50 contexts per concept for GPT-2 and Llama,
and 100 for Qwen, reused across layers. The 8B main runs build the 200+200
training contexts from C4 when the cache is missing. Use
`--context-cache /path/to/cache` to reuse a prepared cache.

### Full-metric checks and timing

Use the supplementary environment. Fixed input contexts and concept pairs are
included, so these runs do not require C4 screening.

```bash
python scripts/run_qwen_fidelity.py --model-name /path/to/Qwen3-8B --resume
python scripts/run_qwen_timing.py   --model-dir  /path/to/Qwen3-8B --resume
```

The fidelity check uses 20 fixed contexts. The timing experiment uses five
fixed contexts and fits its CAA direction from the included training inputs
before timing. Each measured case covers metric construction, calibration,
trajectory evaluation, and localization of all four targets, with the model
already loaded.

## Analyze a run

The main runners save case JSONL files. After completing the runs, compute the
statistics and common-success comparisons with:

```bash
python scripts/analyze_stats.py \
  --cases gpt2-small=runs/gpt2/experiment_2_final_cases.jsonl \
  --cases llama-3-8b=runs/llama/experiment_llama_cases.jsonl \
  --cases qwen3-8b=runs/qwen3/experiment_qwen3_cases.jsonl \
  --output-dir runs/statistics

python scripts/analyze_common_support.py
python scripts/analyze_metric_ladder.py qwen3-8b
```

`analyze_reachability.py` and `analyze_depth.py` accept the same `--cases MODEL=JSONL`
inputs. `summarize_paper_additions.py` summarizes the regenerated common-support,
Qwen fidelity, and timing results. Use `--help` for input and output options.

## Layout

```text
configs/    Experiment settings
src/        Model implementations and supplementary experiments
scripts/    Run and analyze experiments
data/      Concept pairs and fixed input contexts
figures/    Paper figures
```

## Citation

```bibtex
@misc{wang2026fishback,
  title={{FishBack}: Pullback Fisher Geometry for Optimal Activation Steering in Transformers},
  author={Wang, Sihan and Zhao, Jiayi and Cao, Qingyan and Yao, Hongbo and Shu, Lin},
  year={2026},
  eprint={2605.17231},
  archivePrefix={arXiv},
  primaryClass={cs.LG}
}
```
