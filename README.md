# Fine-Tuning Gemma 4 on Google Cloud

End-to-end pipeline for fine-tuning Google's **Gemma 4** model family — from automated training data generation with Gemini, to QLoRA fine-tuning on Vertex AI, to deployment on a vLLM-powered endpoint.

## Gemma 4 Model Family

| Model | Architecture | Total Params | Active Params/Token | 4-bit VRAM | Context |
|-------|-------------|-------------|---------------------|------------|---------|
| `gemma-4-E2B-it` | Dense | 2B | 2B | ~1 GB | 32K |
| `gemma-4-E4B-it` | Dense | 8B | 8B | ~4 GB | 128K |
| `gemma-4-26B-A4B-it` | MoE (128 experts, top-8) | 26B | ~4B | ~13 GB | 128K |
| `gemma-4-31B-it` | Dense | 31B | 31B | ~16 GB | 256K |

This project fine-tunes the **26B MoE** and **31B Dense** variants using QLoRA on NVIDIA H100/A100 GPUs.

## Notebooks

| # | Notebook | What It Does | Runs On |
|---|----------|-------------|---------|
| **00** | `00_prepare_training_data.ipynb` | Generate Q&A training data from enterprise documents using Gemini | Workbench (CPU) |
| 01 | `01_gemma4_qlora_finetune.ipynb` | QLoRA fine-tuning with PEFT + TRL | GPU server (A100 80GB) |
| 02 | `02_gemma4_unsloth_finetune.ipynb` | Optimized LoRA fine-tuning with Unsloth (~1.5x faster) | GPU server (A100 80GB) |
| 03 | `03_gemma4_vertex_ai_finetune.ipynb` | Vertex AI serverless training for 26B MoE | Workbench → Vertex AI (H100) |
| **04** | `04_gemma4_31B_vertex_ai_finetune.ipynb` | Vertex AI serverless training for 31B Dense | Workbench → Vertex AI (H100) |

**NB00** and **NB04** are the primary notebooks — NB00 creates the training data, NB04 runs the production fine-tuning pipeline on Vertex AI.

---

## NB00 — Prepare Training Data with Gemini

**The problem**: You have enterprise documents (design docs, runbooks, code, business rules) but fine-tuning needs conversational Q&A pairs. Writing them manually is slow and inconsistent.

**The solution**: Feed your documents to **Gemini on Vertex AI**, which automatically generates high-quality question-answer pairs. You review, edit, and export as a training dataset.

```
Your Documents  →  Gemini generates Q&A  →  You review & edit  →  Training dataset (JSON)
  (raw text)           (automatic)             (quality check)       (ready for NB01-NB04)
```

### How It Works

1. **Drop your documents** into `~/gemma_fine_tuning/source_documents/` — supports `.txt`, `.md`, `.py`, `.java`, `.go`, `.js`, `.ts`, `.yaml`
2. **Gemini reads each document** and generates 5-10 Q&A pairs per document (or per chunk for long documents)
3. **Three prompt templates** auto-selected by file type:
   - **General** — for design docs, tech specs, business rules
   - **Code** — asks about function purpose, parameters, error handling (not "show me the code")
   - **Process** — focuses on steps, timelines, approvals, escalation paths
4. **Multi-turn conversations** optionally generated (3-4 turn dialogues for deeper knowledge)
5. **Review & export** — inspect generated pairs, remove low-quality ones, save to JSON

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model for Q&A generation. Use `gemini-2.5-pro` for higher quality |
| `DOCS_FOLDER` | `~/gemma_fine_tuning/source_documents/` | Input folder containing your documents |
| `OUTPUT_FILE` | `~/gemma_fine_tuning/custom_data/training_data.json` | Output JSON file |
| `FILE_TYPES` | `*.txt, *.md, *.py, *.java, *.go, *.js, *.ts, *.yaml` | File extensions to process |
| `chunk_size` | `4000` | Max characters per chunk (long docs are split at paragraph boundaries) |

### Output Format

The output JSON follows the [mlabonne/FineTome-100k](https://huggingface.co/datasets/mlabonne/FineTome-100k) schema, compatible with all downstream notebooks:

```json
[
  {
    "conversations": [
      {"from": "user", "value": "Can I deploy to production on a Friday?"},
      {"from": "model", "value": "No. Production deployments are only allowed Tuesday through Thursday..."}
    ]
  }
]
```

### Export Options

| Destination | Command | Use With |
|-------------|---------|----------|
| **GCS** (recommended) | Auto-uploaded to `gs://gemma4-fine-tuning/custom_data/training_data.json` | NB03, NB04 (Vertex AI) |
| **HuggingFace Hub** | `hf_dataset.push_to_hub("username/dataset", private=True)` | NB01, NB02 (local GPU) |
| **Local JSON** | Already saved to `~/gemma_fine_tuning/custom_data/` | NB01, NB02 (local GPU) |

### Tips for Production Data

- Use `gemini-2.5-pro` instead of `flash` for higher-quality Q&A generation
- Aim for **1,000-3,000 Q&A pairs** for solid domain knowledge
- Mix single-turn and multi-turn examples (~80/20 ratio)
- Have domain experts review at least a sample of the generated data
- Re-generate periodically as your documents are updated

---

## NB04 — Fine-Tune Gemma 4 31B Dense on Vertex AI

Production fine-tuning pipeline for the **31B Dense model** — Google's largest dense Gemma model where every parameter is active on every token. Uses **QLoRA** (mandatory — 31B in BF16 is ~62GB, won't fit with optimizer states) and runs on **Vertex AI Serverless Training** with H100 Spot VMs.

### Why 31B Dense over 26B MoE?

| | 26B MoE (NB03) | 31B Dense (NB04) |
|---|---|---|
| Active params/token | ~4B | **31B** (all active) |
| Quality | Great for general tasks | **Higher quality** — every param contributes |
| Speed | Faster inference | Slower (more compute) |
| Context | 128K | **256K** |
| Best for | Cost-efficient inference | Maximum quality, long-context tasks |

### Architecture

```
Workbench (this notebook)              Vertex AI
┌─────────────────────────┐      ┌──────────────────────────┐
│ 1. Write training script│      │ 4. Provision H100 GPU    │
│ 2. Build Docker container│─────→│ 5. Pull container        │
│ 3. Submit training job  │      │ 6. Run training script   │
│                         │←─────│ 7. Merge LoRA + save GCS │
│ 8. Register model       │      └──────────────────────────┘
│ 9. Deploy to endpoint   │
│ 10. Run eval benchmarks │
└─────────────────────────┘
```

### End-to-End Sections

| Section | What It Does |
|---------|-------------|
| 1 | GCS bucket setup |
| 2 | Training script (`gemma4_31B_train.py`) — QLoRA + LoRA merge |
| 3 | Build/reuse Docker container (CUDA 12.6, PyTorch, TRL, PEFT) |
| 4-5 | Submit & monitor Vertex AI training job (H100 Spot) |
| 6 | Download & test fine-tuned model locally |
| 7 | Register in Vertex AI Model Registry |
| 8 | Deploy to endpoint with vLLM serving |
| 9 | Evaluate with lm-eval-harness (CoQA, HellaSwag, ARC) |
| 10 | Cleanup (undeploy, delete endpoint) |

### Key Parameters

#### Training Job

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_ID` | `google/gemma-4-31B-it` | HuggingFace model ID |
| `MACHINE_TYPE` | `a3-highgpu-1g` | Vertex AI machine type |
| `ACCELERATOR_TYPE` | `NVIDIA_H100_80GB` | GPU type |
| `ACCELERATOR_COUNT` | `1` | Number of GPUs |
| `scheduling_strategy` | `SPOT` | Use Spot VMs for ~70% cost savings |

#### Training Script (`gemma4_31B_train.py`)

| Env Variable | Default | Description |
|-------------|---------|-------------|
| `MODEL_ID` | `google/gemma-4-31B-it` | Model to fine-tune |
| `DATASET_GCS_PATH` | *(empty)* | GCS path to NB00 output (e.g., `gs://bucket/custom_data/training_data.json`) |
| `DATASET_NAME` | `mlabonne/FineTome-100k` | HuggingFace dataset fallback if GCS path not set |
| `DATASET_SPLIT` | `train[:5000]` | Dataset split/subset |
| `NUM_EPOCHS` | `1` | Training epochs |
| `BATCH_SIZE` | `1` | Per-device batch size |
| `LEARNING_RATE` | `1e-4` | Learning rate (lower than MoE for stability) |
| `LORA_R` | `32` | LoRA rank (higher than MoE — dense model benefits) |
| `LORA_ALPHA` | `64` | LoRA alpha (2x rank) |

#### QLoRA Configuration

| Parameter | Value | Why |
|-----------|-------|-----|
| Quantization | 4-bit NF4 | 31B in BF16 = 62GB — won't fit on single GPU |
| Double quantization | Enabled | Saves ~0.4GB on quantization constants |
| Compute dtype | BF16 | Stable mixed precision on H100 |
| Gradient checkpointing | Enabled | Trades compute for VRAM |
| Gradient accumulation | 16 | Larger effective batch compensates for batch_size=1 |
| Optimizer | AdamW 8-bit | Memory-efficient optimizer |
| LR scheduler | Cosine | Smooth decay with warmup |

#### VRAM Budget (H100 80GB)

| Component | Size |
|-----------|------|
| Model weights (4-bit) | ~16 GB |
| LoRA adapters (r=32) | ~0.5 GB |
| Gradients | ~8 GB |
| AdamW 8-bit optimizer | ~12 GB |
| Activations (grad checkpoint) | ~8 GB |
| **Total** | **~45-55 GB** |
| H100 available | 80 GB |
| **Headroom** | **~25 GB** |

#### LoRA Target Modules

LoRA adapters are injected into the **language model** attention and MLP projections only. Vision/audio towers are frozen (~550M params):

```
model.language_model.*.q_proj   # Query projection
model.language_model.*.k_proj   # Key projection
model.language_model.*.v_proj   # Value projection
model.language_model.*.o_proj   # Output projection
model.language_model.*.gate_proj  # MLP gate
model.language_model.*.up_proj    # MLP up
model.language_model.*.down_proj  # MLP down
```

### LoRA Merge

After training, LoRA adapters are **merged into the base model** using `merge_and_unload()`. This produces a **standalone model** that can be deployed directly — no base model reference or `--enable-lora` flag needed.

```python
merged_model = trainer.model.merge_and_unload()
merged_model.save_pretrained(output_dir, safe_serialization=True)
```

### Deployment

The merged model is deployed to a **Vertex AI Endpoint** with Google's vLLM serving container:

| Parameter | Value |
|-----------|-------|
| Serving container | `pytorch-vllm-serve:stable` |
| Inference GPU | A100 40GB (16GB model in 4-bit fits easily) |
| `tensor-parallel-size` | 1 |
| `max-model-len` | 4096 |
| `gpu-memory-utilization` | 0.9 |

### Cost Estimate

| Phase | GPU | Duration | Cost (Spot) |
|-------|-----|----------|-------------|
| Training (5K samples, 1 epoch) | H100 80GB | ~60-90 min | ~$5-10 |
| Inference | A100 40GB | Per hour | ~$3/hr |

### Custom Data Collator

Gemma 4 is multimodal and requires `mm_token_type_ids` to distinguish text (0) from image (1) tokens. For text-only fine-tuning, the `Gemma4TextDataCollator` injects all-zero `mm_token_type_ids`. It also handles SFTTrainer's pre-tokenization (TRL v1.0+ tokenizes the dataset before passing to the collator).

### Docker Container

The training container (`Dockerfile`) is built with Cloud Build and pushed to Artifact Registry:

| Component | Version |
|-----------|---------|
| Base image | `nvidia/cuda:12.6.3-devel-ubuntu24.04` |
| Python | 3.11 (via uv) |
| PyTorch | >= 2.5.0 (CUDA 12.6) |
| Transformers | >= 5.5.0 |
| TRL | >= 1.0.0 |
| PEFT | >= 0.14.0 |
| bitsandbytes | >= 0.44.0 |

---

## NB01-NB03 (Brief)

### NB01 — QLoRA with PEFT + TRL (Local GPU)

Standard QLoRA fine-tuning of the 26B MoE model on a local A100 80GB. Uses `bitsandbytes` for 4-bit NF4 quantization, `peft` for LoRA injection, and `trl.SFTTrainer` for supervised fine-tuning. Saves LoRA adapter weights only (~50-200MB). Good for experimentation and iteration.

**Key params**: `LORA_R=16`, `LORA_ALPHA=32`, `LEARNING_RATE=2e-4`, `BATCH_SIZE=1`, `GRAD_ACCUM_STEPS=8`

### NB02 — Unsloth (Local GPU)

Same task as NB01 but using [Unsloth](https://github.com/unslothai/unsloth) for ~1.5x faster training with ~60% less VRAM via custom CUDA kernels. Requires a separate conda environment (`unsloth` kernel). Supports GGUF export for llama.cpp/Ollama.

**Key params**: `MAX_SEQ_LENGTH=8192`, `r=16`, `lora_alpha=32`, `max_steps=100`

### NB03 — Vertex AI Training for 26B MoE

Same Vertex AI pipeline as NB04 but for the 26B MoE model. Supports both BF16 full training (smaller models) and QLoRA (larger models). The training script (`gemma4_train.py`) auto-selects based on `USE_QLORA` env var. LoRA is merged into the base model when QLoRA is used.

**Key params**: `USE_QLORA=1`, `LORA_R=16`, `LORA_ALPHA=32`, `LEARNING_RATE=2e-4`, `gradient_accumulation_steps=8`

---

## Standalone Training Scripts

Two standalone Python scripts are provided for use outside the notebooks:

| Script | Model | Method |
|--------|-------|--------|
| `gemma4_train.py` | 26B MoE (any Gemma 4) | BF16 or QLoRA (configurable) |
| `gemma4_31B_train.py` | 31B Dense | QLoRA only |

Both scripts are configured entirely via environment variables and can be run directly:

```bash
# Upload to GCS
gcloud storage cp gemma4_train.py gs://gemma4-fine-tuning/gemma4_train.py
gcloud storage cp gemma4_31B_train.py gs://gemma4-fine-tuning/gemma4_31B_train.py
```

---

## Prerequisites

- **Google Cloud Project** with Vertex AI, Artifact Registry, Cloud Build, and Storage APIs enabled
- **HuggingFace account** with access to [Gemma 4 gated models](https://huggingface.co/google/gemma-4-31B-it) and a valid `HF_TOKEN`
- **GPU quota** in Vertex AI: at least 1x `NVIDIA_H100_80GB` (Spot or on-demand) in your region
- **GCS bucket** for storing training scripts, data, and model artifacts
- For NB01/NB02: A local GPU server with NVIDIA A100 80GB

## References

- [Gemma 4 on HuggingFace](https://huggingface.co/collections/google/gemma-4-686e18e258e5649816caf3ff)
- [HuggingFace: Fine-tune Gemma 4 with TRL on Vertex AI](https://huggingface.co/docs/google-cloud/examples/vertex-ai-notebooks-fine-tune-gemma-4)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314) — Dettmers et al. (2023)
- [LoRA Paper](https://arxiv.org/abs/2106.09685) — Hu et al. (2021)
- [Vertex AI Custom Training](https://cloud.google.com/vertex-ai/docs/training/create-custom-container)
- [Unsloth](https://github.com/unslothai/unsloth)
