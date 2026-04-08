# Kernel Setup Guide

This guide explains how to set up the Python environments and Jupyter kernels required to run the fine-tuning notebooks in this project.

## Prerequisites

- NVIDIA GPU with CUDA support (tested on A100 80GB)
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) installed
- HuggingFace account with Gemma 4 model access ([accept license here](https://huggingface.co/google/gemma-4-26B-A4B-it))

## Environment 1: `llm` (for NB01 and NB03)

This environment runs the standard HuggingFace fine-tuning stack: transformers, PEFT, TRL, and bitsandbytes.

### Create Environment

```bash
conda create -n llm python=3.12 -y
conda activate llm
```

### Install Packages

```bash
# PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Fine-tuning stack
pip install transformers>=5.5.0 \
            peft>=0.18.0 \
            trl>=1.0.0 \
            datasets>=4.0.0 \
            accelerate>=1.0.0 \
            bitsandbytes>=0.49.0

# For Vertex AI notebook (NB03)
pip install google-cloud-aiplatform huggingface_hub
```

### Register Jupyter Kernel

```bash
pip install ipykernel
python -m ipykernel install --user --name llm --display-name "Python (llm)"
```

### Verify

```bash
python -c "
import torch, transformers, peft, trl, datasets, bitsandbytes, accelerate
print('All imports OK')
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
print('transformers:', transformers.__version__)
print('peft:', peft.__version__)
print('trl:', trl.__version__)
"
```

Expected output:
```
All imports OK
PyTorch: 2.5.1+cu121 CUDA: True
transformers: 5.5.0
peft: 0.18.1
trl: 1.0.0
```

---

## Environment 2: `unsloth` (for NB02)

Unsloth provides optimized LoRA fine-tuning that is ~1.5x faster with ~60% less VRAM. It has its own PyTorch and transformers versions.

**IMPORTANT**: Keep this environment separate from `llm`. Unsloth ships its own PyTorch build with custom CUDA kernels. Mixing the two will cause version conflicts.

### Create Environment

```bash
conda create -n unsloth python=3.11 -y
conda activate unsloth
```

### Install Unsloth

```bash
pip install unsloth
```

This installs PyTorch, transformers, PEFT, TRL, bitsandbytes, and all other dependencies automatically.

### Register Jupyter Kernel

```bash
pip install ipykernel
python -m ipykernel install --user --name unsloth --display-name "Python (Unsloth)"
```

For system-wide installation (all users):
```bash
sudo python -m ipykernel install --name unsloth --display-name "Python (Unsloth)"
```

### Verify

```bash
python -c "
import torch
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
from unsloth import FastModel
print('Unsloth loaded OK')
"
```

Expected output:
```
PyTorch: 2.10.0+cu128 CUDA: True
Unsloth loaded OK
```

---

## HuggingFace Authentication

All notebooks require access to gated Gemma 4 models. Authenticate once:

```bash
# Option 1: CLI login (interactive)
huggingface-cli login

# Option 2: Environment variable
export HF_TOKEN="your_token_here"
```

Make sure you've accepted the Gemma 4 license at:
- [gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)
- [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)

---

## Notebook → Kernel Mapping

| Notebook | Kernel | Environment |
|----------|--------|-------------|
| `01_gemma4_qlora_finetune.ipynb` | Python (llm) | `llm` |
| `02_gemma4_unsloth_finetune.ipynb` | Python (Unsloth) | `unsloth` |
| `03_gemma4_vertex_ai_finetune.ipynb` | Python (llm) | `llm` |

---

## Troubleshooting

### "No module named 'unsloth'"
You're running NB02 with the wrong kernel. Switch to "Python (Unsloth)" in Jupyter.

### "No module named 'peft'" or "'trl'"
You're running NB01/NB03 with the wrong kernel. Switch to "Python (llm)" in Jupyter.

### CUDA out of memory
- For the 26B MoE model, ensure QLoRA (4-bit) is enabled — this reduces VRAM from ~52GB to ~13GB
- Reduce `MAX_SEQ_LENGTH` (try 1024 instead of 2048)
- Reduce `BATCH_SIZE` to 1
- Enable gradient checkpointing (enabled by default in all notebooks)

### Unsloth Flash Attention warning
```
Unsloth: Your Flash Attention 2 installation seems to be broken. Using Xformers instead.
```
This is harmless. Unsloth falls back to xformers with no performance impact.

### Kernel not visible in Jupyter
Restart JupyterLab or run:
```bash
jupyter kernelspec list
```
If the kernel is missing, re-run the `ipykernel install` command from the relevant section above.

---

## GPU Requirements

| Model | Method | Min VRAM | Recommended |
|-------|--------|----------|-------------|
| Gemma 4 E4B (8B) | QLoRA 4-bit | 10 GB | 16+ GB |
| Gemma 4 E4B (8B) | Full BF16 | 18 GB | 24+ GB |
| Gemma 4 26B MoE | QLoRA 4-bit | 20 GB | 40+ GB |
| Gemma 4 26B MoE | Full BF16 | 55 GB | 80 GB |

All notebooks in this project are tested on **NVIDIA A100 80GB**.
