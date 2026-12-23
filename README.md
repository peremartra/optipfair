<div align="center">
  <img src="images/optiPfair.png" alt="optipfair Logo" width="600"/>
  <h1>optipfair</h1>
  <strong>Shrink large language models without losing what makes them useful.</strong><br/>Structured pruning · Knowledge distillation · Bias analysis
</div>

<p align="center">
  <a href="https://pypi.org/project/optipfair/"><img alt="PyPI Version" src="https://img.shields.io/pypi/v/optipfair?color=blue"></a>
  <a href="https://pypi.org/project/optipfair/"><img alt="Downloads" src="https://img.shields.io/pypi/dm/optipfair?color=orange"></a>
  <a href="https://github.com/peremartra/optipfair/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/peremartra/optipfair?color=green"></a>
  <a href="#hardware"><img alt="Runs on Apple Silicon (MPS)" src="https://img.shields.io/badge/Runs%20on-Apple%20Silicon%20(MPS)-black?logo=apple&logoColor=white"></a>
  <a href="https://github.com/peremartra/optipfair/stargazers"><img alt="GitHub Stars" src="https://img.shields.io/github/stars/peremartra/optipfair?style=social"></a>
</p>

<div align="center">
  <a href="https://peremartra.github.io/optipfair/">Documentation</a>
  ·
  <a href="https://github.com/peremartra/optipfair/issues">Report Bug</a>
  ·
  <a href="https://github.com/peremartra/optipfair/issues">Request Feature</a>
  
</div>


>**Companion Library:** OptiPFair is the official open-source implementation for the upcoming Manning book **[Rearchitecting LLMs](https://hubs.la/Q040tvsK0)**. Explore the theory, mechanics, and advanced research behind these algorithms in the [book's repository](https://github.com/peremartra/Rearchitecting-LLMs).
---

## Make your LLM smaller. Keep what matters.

Big language models are expensive to run. OptiPFair removes the parts of a model that contribute the least, then trains it back to health, so you get a **smaller, faster model that still works**.

```
Qwen3-0.6B Specialist   ██████████████████████████  596M params (28L · 3072 MLP)   100% baseline
      Model M (KD)      █████████████████████       490M params (25L · 2304 MLP)   −18% size (−24% non-emb) · 96.2% retention
      Model S (KD)      ██████████████████          415M params (22L · 1792 MLP)   −30% size (−41% non-emb) · 94.2% retention · 20% faster
```

<table>
<tr>
<td width="33%" valign="top">

### ✂️ Prune
Cut whole layers (**depth**) or neurons inside each layer (**width**), or both on the same model.

</td>
<td width="33%" valign="top">

### 🎓 Recover
Heal the pruned model with built-in **knowledge distillation**. No custom training loop needed.

</td>
<td width="33%" valign="top">

### 🔍 Inspect
See how a model treats demographic attributes with **bias visualizations** on internal activations.

</td>
</tr>
</table>

Works with Llama, Mistral, Gemma, Qwen (including multimodal VLMs like Qwen3.5, Qwen3-VL, and Gemma 3) and other GLU-based models, on **NVIDIA GPUs, Apple Silicon and CPU**.

> 🍎 **New in 0.5.2: now runs on Mac.** Apple Silicon GPUs (MPS) are picked up automatically, no code changes needed.

---

## How it works

```mermaid
flowchart LR
    A["🔍 <b>Analyze</b><br/>which parts<br/>matter most?"] --> B["✂️ <b>Prune</b><br/>remove the least useful<br/>layers and neurons"]
    B --> C["🎓 <b>Distill</b><br/>recover the lost<br/>performance"]
    C --> D["🚀 <b>Deploy</b><br/>smaller, faster,<br/>cheaper model"]

    style A fill:#e8f1ff,stroke:#3b82f6,color:#111
    style B fill:#ffeaea,stroke:#ef4444,color:#111
    style C fill:#fff4dc,stroke:#f59e0b,color:#111
    style D fill:#e6f8ec,stroke:#22c55e,color:#111
```

### Try it in 30 seconds

```python
import optipfair as opf

# Remove 20% of the neurons in every MLP layer
pruned = opf.prune_model(model, pruning_type="MLP_GLU", pruning_percentage=20)
```

That's it. Want to go further? Remove entire layers and distill the result:

<details>
<summary><b>Show the full pipeline (analyze → depth → width → distill)</b></summary>

```python
from copy import deepcopy
import optipfair as opf

# 1. Analyze layer importance on the teacher (returns a Dict[int, float])
importance = opf.analyze_layer_importance(teacher, calib_dataloader)

# 2. Identify the N least important layers
n_layers_to_remove = 5
sorted_layers = sorted(importance.items(), key=lambda x: x[1])
least_important_indices = [idx for idx, score in sorted_layers[:n_layers_to_remove]]

# Clone before pruning (pruning modifies the model in-place)
student = deepcopy(teacher)

# 3a. Depth pruning: remove those layers entirely
student, depth_stats = opf.prune_model(
    model=student,
    pruning_type="DEPTH",
    layer_indices=least_important_indices,
    return_stats=True,
)

# 3b. Width pruning: reduce neuron count across all remaining GLU MLP layers
student, width_stats = opf.prune_model(
    model=student,
    pruning_type="MLP_GLU",
    pruning_percentage=20,
    neuron_selection_method="PPM",
    return_stats=True,
)

# 4. Recover performance with knowledge distillation
trained_student, distill_stats = opf.distill_model(
    student_model=student,
    teacher_model=teacher,
    dataloader=train_dataloader,
    epochs=3,
    alpha=0.6,  # Weight for the task loss
    beta=0.4,   # Weight for the soft-label (logits) loss
    return_stats=True,
)
```

Four functions. One pipeline. Distillation is optional but recommended after aggressive pruning.

</details>

---

## Pruning Strategies

### Depth Pruning — Remove entire layers
Best for aggressive size reduction. Eliminates the least important transformer blocks entirely based on calibration data.

```python
# Analyze which layers contribute least
importance = opf.analyze_layer_importance(model, dataloader)

# Remove the bottom N layers by importance score (in-place)
model = opf.prune_model_depth(model, layer_indices=[13, 23, 25])
```

---

### Width Pruning — Reduce neurons per layer
Best for fine-grained control. Shrinks the internal dimensions of MLP layers while preserving depth. The default method is **PPM (Peak-to-Peak Magnitude)**, formally described in:

> *Martra, P. (2025). Fragile Knowledge, Robust Instruction-Following: The Width Pruning Dichotomy in Llama-3.2. [ArXiv](https://arxiv.org/abs/2512.22671)*

```python
model = opf.prune_model(
    model=model,
    pruning_type="MLP_GLU",
    pruning_percentage=20,           # Remove 20% of neurons across all MLP layers
    neuron_selection_method="PPM",
    # dataloader=calib_dataloader,   # Optional: data-driven hybrid PPM
    # expansion_divisor=128,         # Optional: align size to 32, 64, 128, or 256
)
```

> Width pruning applies uniformly across all MLP layers so every block shares a valid `intermediate_size` (to silence neurons in specific layers without changing tensor shapes, use `opf.zero_neurons_mlp`). For backward compatibility, `"MAW"` is still accepted and maps to PPM.

---

### Combining Both — Cascaded Model Families
Apply depth pruning first to eliminate the weakest layers, then data-driven width pruning to slim down the surviving MLPs, and recover performance with knowledge distillation. Repeat in cascade (`T → M → S`) to build a whole model family:

```python
from copy import deepcopy

student = deepcopy(teacher)

# First pass: remove the least important layers
student = opf.prune_model_depth(student, layer_indices=[13, 23, 25])

# Second pass: data-driven width pruning down to 225% MLP expansion
student = opf.prune_model(
    model=student,
    pruning_type="MLP_GLU",
    neuron_selection_method="PPM",
    pruning_percentage=None,
    expansion_rate=225,
    expansion_divisor=128,
    dataloader=calib_dataloader,
)

# Recover with knowledge distillation (opf.distill_model)
model_m, stats = opf.distill_model(
    student_model=student,
    teacher_model=teacher,
    dataloader=train_dataloader,
    alpha=0.3,
    beta=0.7,
    temperature=1.1,
    skew_alpha=0.15,
    epochs=12,
    learning_rate=3e-5,
    accumulation_steps=4,
    return_stats=True,
)
```

**Real-world Capstone ([Rearchitecting LLMs, Ch. 13](https://github.com/peremartra/Rearchitecting-LLMs/tree/main/CH13))** — Cascaded `Qwen3-0.6B` tool-calling specialist family (`T → M → S`), built end-to-end with `optipfair` (`analyze_layer_importance` → `prune_model` → `distill_model`) and published on Hugging Face ([Teacher T](https://huggingface.co/oopere/qwen3-0.6b-weather-geo-specialist) · [Model M](https://huggingface.co/oopere/qwen3-0.6b-weather-geo-M) · [Model S](https://huggingface.co/oopere/qwen3-0.6b-weather-geo-S)):

| Metric | Teacher `T` | Model `M` (from `T`) | Model `S` (from `M`) |
|--------|-------------|----------------------|----------------------|
| Layers | 28 | 25 | **22** |
| MLP Intermediate (Expansion) | 3072 (300%) | 2304 (225%) | **1792 (175%)** |
| Total Parameters | 596.0M | 489.9M (−17.8%) | **415.2M (−30.3%)** |
| Non-Embedding Parameters | 440.5M | 334.3M (−24.1%) | **259.6M (−41.1%)** |
| Performance Retention (pre-KD) | — | 34.6% | 26.9% |
| **Performance Retention (`opf.distill_model`)** | **100%** | **96.2%** | **94.2%** |

> With confidence-gated routing (`S → T`), **Model `S` serves 87% of requests on its own** (at `0.80×` standalone latency) while the family achieves **100% performance retention** vs Teacher `T`.

---

## Installation

```bash
pip install optipfair

# With visualization dependencies (bias analysis)
pip install "optipfair[viz]"
```

### Hardware

Runs on NVIDIA GPUs (CUDA), Apple Silicon GPUs (MPS / Metal) and CPU. Load your model with
`optipfair.get_device()` and every pruning, analysis and distillation step runs there:

```python
from transformers import AutoModelForCausalLM
import optipfair as opf

device = opf.get_device()  # CUDA -> MPS -> CPU; override with OPTIPFAIR_DEVICE=cpu|mps|cuda
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=opf.get_default_dtype(device), device_map=str(device)
)
```

The CLI takes `--device auto|cuda|mps|cpu`.

---

## Notebooks

| Notebook | Description | Link |
|----------|-------------|------|
| **Knowledge Distillation** | Full pipeline: prune → distill → push to HF → lm_eval benchmarks → VRAM comparison | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peremartra/optipfair/blob/main/examples/knowledge_distillation.ipynb) |
| **Knowledge Distillation Express** | Compact distillation loop with lm_eval benchmarks | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peremartra/optipfair/blob/main/examples/knowledge_distillation_express.ipynb) |
| **Depth Pruning** | Remove entire transformer layers from models like Llama-3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peremartra/optipfair/blob/main/examples/depth_pruning.ipynb) |
| **Layer Importance Analysis** | Identify which layers contribute least to model performance | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peremartra/optipfair/blob/main/examples/layer_importance_analysis.ipynb) |
| **Multimodal Width Pruning** | Bias analysis and MLP width pruning on vision-language models (VLMs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peremartra/optipfair/blob/main/examples/multimodal_width_pruning.ipynb) |

---

## Knowledge Distillation — API Reference

`opf.distill_model()` trains the pruned model to recover performance using a combined loss (cross-entropy + Skew KLD). No custom training loop required.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `alpha` | `0.6` | Weight of task loss (cross-entropy; masks `-100` / padding) |
| `beta` | `0.4` | Weight of logits loss (Skew KLD) |
| `gamma` / `delta` | `0.0` | Feature alignment (`gamma`) and dynamics (`delta`) — `0.0` for logits-only KD |
| `temperature` | `2.0` | Softens teacher distribution for transfer |
| `skew_alpha` | `0.4` | Skew KLD interpolation factor between student and teacher |
| `layer_mapping_strategy` | `"uniform"` | Layer alignment (`"uniform"` or `"last"`) when `gamma > 0` or `delta > 0` |
| `layer_map` | `None` | Explicit teacher block index per student block (overrides strategy) |
| `epochs` / `learning_rate` | `3` / `4e-5` | Training epochs and AdamW learning rate (trains `requires_grad=True` params) |
| `scheduler` | `"cosine"` | LR scheduler (`"cosine"` or `"none"`) |
| `warmup_ratio` | `0.05` | Fraction of optimization steps for LR warmup |
| `accumulation_steps` | `4` | Gradient accumulation steps |
| `step_callback` | `None` | Optional optimizer-step callback (`callback_every_steps` sets interval; return `True` to stop early) |
| `return_stats` | `False` | Returns `(trained_student, stats)` with `loss_history`, timing, and layer map |

> **Tip:** Use `optipfair_llm_reference_manual.txt` with any LLM assistant (ChatGPT, Claude) for guided help tuning these parameters.

---

## Bias Analysis

OptiPFair includes tools to visualize how a model processes demographic attributes — analyzing internal activations rather than outputs. Three visualization types: PCA, Mean Difference, and Layer Heatmap.

**[🚀 Try the Live Demo on HF Spaces](https://huggingface.co/spaces/oopere/optipfair-bias-analyzer)** — no setup required.

For a deployable REST API with Gradio frontend, see **[OptiPFair-API](https://github.com/peremartra/optipfair-api)**.

---

## Citation

```bibtex
@software{optipfair2026,
  author = {Martra, Pere},
  title = {OptiPFair: Structured Pruning and Knowledge Distillation for Large Language Models},
  version = {0.5.2},
  year = {2026},
  doi = {10.5281/zenodo.20473491},
  url = {https://github.com/peremartra/optipfair}
}
```

---

<div align="center">

**[⭐ Star this repo](https://github.com/peremartra/optipfair/stargazers) · [🐛 Report Bug](https://github.com/peremartra/optipfair/issues) · [📖 Documentation](https://peremartra.github.io/optipfair/)**

Made with ❤️ by [Pere Martra](https://github.com/peremartra)

</div>
