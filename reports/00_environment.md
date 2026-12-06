# Phase 0 — Environment

Status: **done**. `scripts/smoke_test.py` loads DINOv3 and SAM 3 and runs each on one image without error (results below). The image was synthetic, because the dataset is not installed yet. (The script was deleted on 2026-12-05, when the project dropped the few-shot plan; the results below are from its run.)

Measured on 2026-11-12 / 2026-11-13.

## Machine

| Item | Value | How measured |
|------|-------|--------------|
| OS | Windows 11 Pro 10.0.26100 | system |
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB | `nvidia-smi` |
| GPU driver | 610.78 | `nvidia-smi` |
| RAM | 31.7 GB | `Win32_ComputerSystem` |
| Disk | C: only drive; 17.5 GB free after installing the environment | `Get-PSDrive` |

## Python environment

Virtual environment at `.venv/`, created with `py -3.12 -m venv .venv`.

| Package | Version |
|---------|---------|
| Python | 3.12.9 |
| torch | 2.10.0+cu128 |
| torchvision | 0.25.0+cu128 |
| transformers | 5.22.2 |
| accelerate | 1.15.0 |
| huggingface_hub | 2.4.0 |
| safetensors | 0.8.0 |
| tokenizers | 0.23.3 |
| numpy | 2.5.4 |
| pillow | 13.0.0 |
| pytest | 9.2.0 |

Install commands used:

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --no-cache-dir torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install --no-cache-dir -U "transformers>=4.56.0" accelerate pillow numpy pytest
```

Checks run:

- `torch.cuda.is_available()` → `True`, CUDA 12.8, device name as above.
- `transformers` exposes `Sam3Model`, `Sam3Processor`, `Sam3TrackerModel`.

## Models: facts from the official pages

Sources read: `github.com/facebookresearch/sam3` (README, LICENSE, RELEASE_SAM3p1.md), `huggingface.co/facebook/sam3`, `github.com/facebookresearch/dinov3` (README, LICENSE.md), `huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m`.

### SAM 3

- Prerequisites stated by the README: Python 3.12 or higher, PyTorch 2.7 or higher, CUDA-compatible GPU with CUDA 12.6 or higher. The README's install line pins `torch==2.10.0` from the `cu128` index.
- Checkpoints: Hugging Face repo `facebook/sam3`, **gated** (access request, then `hf auth login`). SAM 3.1 (video multiplex update) is at `facebook/sam3.1`.
- Size: 848M parameters (README). Checkpoint file size and GPU memory need: not stated on the pages read; not measured yet.
- Licence: "SAM License" (last updated November 19, 2025). Redistribution only under the same agreement with a copy attached; publications must acknowledge use of SAM Materials; trade-control and military-use restrictions. Commercial use is not addressed explicitly.
- Windows: not mentioned by the README (install instructions are conda-based).
- `transformers` support: the model card documents `Sam3Model` / `Sam3Processor` (text and box prompts on images) and `Sam3TrackerModel` / `Sam3TrackerProcessor` (point and box prompts), all with model id `facebook/sam3`.

### DINOv3

- Loading through `transformers` needs version 4.56.0 or later (README). The repo's own training/evaluation code needs PyTorch >= 2.7.1 and "expects a Linux environment"; it is not needed for frozen feature extraction.
- Weights: **gated**, both on Hugging Face and through Meta's download form.
- ViT backbones trained on LVD-1689M (web images), with Hugging Face ids:

  | Model | Parameters | Hugging Face id |
  |-------|-----------|-----------------|
  | ViT-S/16 | 21M | `facebook/dinov3-vits16-pretrain-lvd1689m` |
  | ViT-S+/16 | 29M | `facebook/dinov3-vits16plus-pretrain-lvd1689m` |
  | ViT-B/16 | 86M | `facebook/dinov3-vitb16-pretrain-lvd1689m` |
  | ViT-L/16 | 300M | `facebook/dinov3-vitl16-pretrain-lvd1689m` |
  | ViT-H+/16 | 840M | `facebook/dinov3-vith16plus-pretrain-lvd1689m` |
  | ViT-7B/16 | 6,716M | `facebook/dinov3-vit7b16-pretrain-lvd1689m` |

  Satellite-trained (SAT-493M) variants exist for ViT-L/16 and ViT-7B/16 (`facebook/dinov3-vitl16-pretrain-sat493m`, `facebook/dinov3-vit7b16-pretrain-sat493m`). ConvNeXt variants also exist.
- Patch size 16; 4 register tokens per ViT (model card). Inputs should be multiples of 16.
- Licence: "DINOv3 License" (last updated August 19, 2025). Same pattern as the SAM License: redistribution under the same agreement, acknowledgement in publications, trade-control restrictions. No explicit commercial-use clause found.
- How to read intermediate layers through `transformers`: not stated on the pages read. The smoke test requests `output_hidden_states=True`; whether that works is to be confirmed when the model loads.

## Decisions taken

- Both models are loaded through Hugging Face `transformers` rather than the two GitHub repos, because neither repo documents Windows support and `transformers` covers the calls this project needs.
- The smoke test defaults to DINOv3 ViT-B/16. This is a starting point for a 6 GB GPU, not a result: backbone size is an experiment for Phase 4.

## Model access and weight sizes

Access check with the logged-in Hugging Face account (`HfApi.auth_check`), 2026-11-13, after access was requested and granted:

| Repo | Access | Weight file (`model.safetensors`) |
|------|--------|-----------------------------------|
| `facebook/sam3` | OK | 3.2 GiB (the repo also holds `sam3.pt`, 3.21 GiB, not downloaded) |
| `facebook/dinov3-vits16-pretrain-lvd1689m` | OK | 0.08 GiB (not downloaded) |
| `facebook/dinov3-vitb16-pretrain-lvd1689m` | OK | 0.32 GiB |
| `facebook/dinov3-vitl16-pretrain-lvd1689m` | OK | 1.13 GiB (not downloaded) |

Weights are cached in `C:\Users\Admin\.cache\huggingface\hub`. Free space on C: after the downloads: 13.4 GB.

## Smoke test result

Command: `.venv\Scripts\python scripts\smoke_test.py` — one run, exit code 0, `RESULT: OK`.
Input: synthetic 512×512 RGB image (noise background with one red rectangle). Device: the RTX 3050, float32.

| Model | Load time | Forward time | Peak GPU memory | Outputs |
|-------|-----------|--------------|-----------------|---------|
| DINOv3 ViT-B/16 (`AutoModel`) | 17.0 s | 0.78 s | 350 MiB | `last_hidden_state` (1, 201, 768); `pooler_output` (1, 768); `hidden_states` tuple of 13 |
| SAM 3, text prompt "litter" (`Sam3Model`) | 157.7 s | 2.42 s | 3842 MiB | `pred_masks` (1, 200, 288, 288); `pred_boxes` (1, 200, 4); `pred_logits` (1, 200); `presence_logits` (1, 1); `semantic_seg` (1, 1, 288, 288) |
| SAM 3, one point prompt (`Sam3TrackerModel`) | 2.3 s | 1.76 s | 2198 MiB | `pred_masks` (1, 1, 3, 288, 288); `iou_scores` (1, 1, 3); `object_score_logits` (1, 1, 1) |

How to read these numbers:

- Load times for DINOv3 and the SAM 3 text model include the first-time download. Forward times are a single first call (includes CUDA warm-up); they are not benchmarks.
- Peak GPU memory is `torch.cuda.max_memory_allocated()` per model, with the peak counter reset before each model is loaded.
- The DINOv3 image processor resized the input to 224×224 by default, giving 201 tokens (1 class + 4 register + 196 patch). `output_hidden_states=True` works: 13 hidden states are returned, so intermediate layers are reachable for the Phase 4 layer sweep.
- Only forward passes were run. Mask quality was not looked at, and mask post-processing is not implemented yet.

Warnings printed during the run:

- `Sam3TrackerModel.from_pretrained("facebook/sam3")` warns that a `sam3_video` config is being used to instantiate a `sam3_tracker` model. The forward pass ran; whether the point-prompt masks are correct is to be checked on real images in Phase 3.
- `huggingface_hub` cannot use symlinks on this machine (Windows Developer Mode is off), so its cache may use more disk space.

## Not yet measured

- GPU memory and time on real drone images at the tile sizes the pipeline will use.
- Both models loaded at the same time (the test loads them one after another).
