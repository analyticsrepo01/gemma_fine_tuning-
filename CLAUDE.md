# Gemma 4 Fine-Tuning Project

## Project Overview
End-to-end fine-tuning of Gemma 4 models, targeting the **26B-A4B-it MoE** variant with fallback to E4B dense.

## Infrastructure

### Local Machine (Workbench)
- Path: `/home/jupyter/GenAI11/gemma_fine_tuning/`

### Remote GPU Machine (gpu002)
- Path: `/home/jupyter/gemma_fine_tuning/`
- Zone: `asia-southeast1-c`
- GPU: NVIDIA A100-SXM4-80GB (80GB VRAM)
- Disk: 492GB, ~313GB free
- SSH: `gcloud compute ssh gpu002 --zone=asia-southeast1-c`

### GCS Bucket
- `gs://avatar-bucket-notebook/gemma_fine_tuning/`

### Python Environments on gpu002
- **llm** (Python 3.12): peft, trl, datasets, bitsandbytes, accelerate, transformers 5.5.0
  - Kernel: `python3` / `llm`
  - For: NB01 (QLoRA with PEFT/TRL)
- **unsloth** (Python 3.11): unsloth, separate torch/transformers
  - Kernel: `unsloth`
  - For: NB02 (Unsloth fine-tuning)
  - WARNING: Do NOT mix with llm env — different torch versions

## Target Model
- **Primary**: `google/gemma-4-26B-A4B-it` (MoE)
  - 26B total params, ~4B active (128 experts, top-8)
  - 30 layers, hidden_size=2816, head_dim=256
  - QLoRA 4-bit: ~13GB weights, fits A100 80GB
- **Fallback**: `google/gemma-4-E4B-it` (Dense, 8B)
- Cache: `~/models/` on gpu002

## Notebooks
1. `01_gemma4_qlora_finetune.ipynb` — QLoRA with PEFT + TRL (llm kernel)
2. `02_gemma4_unsloth_finetune.ipynb` — Unsloth fine-tuning (unsloth kernel)

## Key Patterns
- Use `AutoModelForCausalLM` (not `AutoModelForMultimodalLM` unless vision fine-tuning)
- Freeze vision/audio towers: `if not name.startswith("model.language_model"): param.requires_grad = False`
- QLoRA: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)`
- Unsloth: `FastModel.from_pretrained(..., load_in_4bit=True)`
