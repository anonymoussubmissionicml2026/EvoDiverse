# EvoDiverse on Equation Discovery

This part of the project runs **EvoDiverse** (evolutionary diverse search with parallel tempering) on the **Equation Discovery** task using the [LLM-SR benchmark](https://huggingface.co/datasets/nnheui/llm-srbench) datasets ([benchmark repo here](https://github.com/deep-symbolic-mathematics/llm-srbench)). It also supports running the **Ensemble** and **Tempering** baselines in the paper on the same benchmark for comparison.

## Overview

- **EvoDiverse**: Multi-pool parallel tempering with migration; maintains diversity across exploration (hot) and exploitation (cold) pools.
- **Ensemble baseline**: Independent pools at fixed temperatures, no migration.
- **Tempering baseline**: Single-pool high-temperature sampling for exploration-focused comparison.

All methods are evaluated on four benchmark datasets: **MatSci**, **ChemReactKinetics**, **PhysOscillator**, and **BioPopGrowth** from [llm-srbench](https://github.com/deep-symbolic-mathematics/llm-srbench)

---

## Setup

Run all commands from the `symbolicreg` directory (inside `equation_discovery`):

```bash
cd PT-LLM/anonymous/equation_discovery/symbolicreg
```

Ensure dependencies are installed and, for API-based models, set the appropriate environment variables (e.g. `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `VLLM_API_KEY`). For local/vLLM servers, start the model server and pass `--port` to match the server.

---

## Run EvoDiverse

Example of run commands are provided in the [run_evodiverse_sr](run_evodiverse_sr.sh) bash file.
For each run, we use the EvoDiverse searcher by passing the corresponding config (`pt_llmsr_*.yaml`) from [configs](symbolicreg/configs). Logs are written under `./logs/<DatasetName>/<SearcherName>/<timestamp>/`; 
<!-- you can tee stdout to a fixed path for convenience. -->

**Template:**

```bash
python eval.py --dataset <DATASET> --searcher_config configs/pt_llmsr_<LLM>.yaml --port <PORT>
```

**Example – EvoDiverse (GPT-5) on all four dataset categories:**  
*(Log subdirectory names match the searcher `name` in the config, e.g. `PTLlmsr-GPT5`.)*

```bash
# MatSci
python eval.py --dataset matsci --searcher_config configs/pt_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/MatSci/PTLlmsr-GPT5/main.txt

# ChemReactKinetics
python eval.py --dataset chem_react --searcher_config configs/pt_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/PTLlmsr-GPT5/main.txt

# PhysOscillator
python eval.py --dataset phys_osc --searcher_config configs/pt_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/PTLlmsr-GPT5/main.txt

# BioPopGrowth
python eval.py --dataset bio_pop_growth --searcher_config configs/pt_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/PTLlmsr-GPT5/main.txt
```

Replace `pt_llmsr_gpt5.yaml` with `pt_llmsr_deepseek.yaml` or `pt_llmsr_vllm.yaml` for other open llm backbones; use `--port 5000` (or your server port) when using a local/vLLM server.

---

## Run Ensemble Baseline

**Template:**

```bash
python eval.py --dataset <DATASET> --searcher_config configs/pt_ensemble_llmsr_<LLM>.yaml --port <PORT> 
```

**Example – Ensemble (GPT-5) on all four datasets:**

```bash
python eval.py --dataset matsci      --searcher_config configs/pt_ensemble_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/MatSci/EnsembleLlmsr-GPT5/main.txt

python eval.py --dataset chem_react  --searcher_config configs/pt_ensemble_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/EnsembleLlmsr-GPT5/main.txt

python eval.py --dataset phys_osc    --searcher_config configs/pt_ensemble_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/EnsembleLlmsr-GPT5/main.txt

python eval.py --dataset bio_pop_growth --searcher_config configs/pt_ensemble_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/EnsembleLlmsr-GPT5/main.txt
```

---

## Run Tempering Baseline

**Template:**

```bash
python eval.py --dataset <DATASET> --searcher_config configs/pt_tempering_llmsr_<MODEL>.yaml --port <PORT> 
```

**Example – Tempering (GPT-5) on all four datasets:**

```bash
python eval.py --dataset matsci      --searcher_config configs/pt_tempering_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/MatSci/TemperingLlmsr-GPT5/main.txt

python eval.py --dataset chem_react  --searcher_config configs/pt_tempering_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/TemperingLlmsr-GPT5/main.txt

python eval.py --dataset phys_osc    --searcher_config configs/pt_tempering_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/TemperingLlmsr-GPT5/main.txt

python eval.py --dataset bio_pop_growth --searcher_config configs/pt_tempering_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/TemperingLlmsr-GPT5/main.txt
```

---

## Dataset ↔ Log Directory Summary

| Dataset (`--dataset`) | Log directory name |
|----------------------|--------------------|
| `matsci`             | `MatSci`           |
| `chem_react`         | `ChemReactKinetics`|
| `phys_osc`           | `PhysOscillator`   |
| `bio_pop_growth`     | `BioPopGrowth`     |

Each run creates a timestamped folder under `./logs/<DatasetName>/<SearcherName>/`. That path is needed later for multi-method analysis.

---

## Evaluation: Multi-Method Analysis

After running EvoDiverse, Ensemble, and Tempering on a dataset, use **multi-method analysis** to compare diversity, scores, and accuracy across methods.

### Analysis Commands

```bash
python multi_method_analysis.py --output_dir <OUTPUT_DIR> --problem_names <PROBLEM_1> <PROBLEM_2> ... [--embedding_types codebert] [--sample_interval 50] [--final_step 1000]
```

**Important:** Edit `multi_method_analysis.py` and set `BASE_LOG_DIR` and the `METHODS` dictionary to point to your **actual run directories** (the timestamped folders under each dataset). The script expects:

- `METHODS`: map from display name to full path of each method’s run directory (e.g. `EvoDiverse`, `Ensemble\n(LLM-SR)`, `Tempering`).
- `BASE_LOG_DIR`: root logs path for the dataset (e.g. `.../logs/BioPopGrowth`).

**Problem names by dataset:**

| Dataset           | Example `--problem_names` |
|-------------------|----------------------------|
| BioPopGrowth      | `BPG0 BPG1 ... BPG23`      |
| PhysOscillator    | `PO0 PO1 ... PO43`  |
| ChemReactKinetics  | `CRK0 CRK1 ... CRK35`      |
| MatSci            | `MatSci0 MatSci1 ... MatSci24` |

**Example – BioPopGrowth (from `symbolicreg`):**

```bash
# 1) Set BASE_LOG_DIR and METHODS in multi_method_analysis.py to your BioPopGrowth run dirs, then:
python multi_method_analysis.py \
  --output_dir ./logs/BioPopGrowth/multi_method_analysis/Bio/DeepSeekV3.2 \
  --problem_names BPG0 BPG1 BPG2 BPG3
```


Repeat with the appropriate `BASE_LOG_DIR`, `METHODS`, `--output_dir`, and `--problem_names` for each dataset.


---

## Quick Reference: Config Files

| Method    | Config pattern                  |
|-----------|----------------------------------|
| EvoDiverse| `configs/pt_llmsr_*.yaml`        |
| Ensemble  | `configs/pt_ensemble_llmsr_*.yaml`|
| Tempering | `configs/pt_tempering_llmsr_*.yaml` |

Model variants: `gpt5`, `deepseek`, `vllm` (and others as added in `configs/`).
