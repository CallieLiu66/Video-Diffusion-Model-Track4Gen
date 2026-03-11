# Unofficial Implementation of Track4Gen Paper

## Project Introduction

This project is an unofficial implementation of the **Track4Gen** paper, which enhances video diffusion models through point tracking technology to generate temporally consistent high-quality videos.

**Project Homepage**: [https://hyeonho99.github.io/track4gen/](https://hyeonho99.github.io/track4gen/)

### Track4Gen Algorithm Description

Track4Gen is a novel video generation method that effectively addresses the **appearance drift** problem in video generation by incorporating **point tracking** capabilities into video diffusion models.

#### Core Ideas

1. **Appearance Drift Problem**: Existing video diffusion models often suffer from gradual changes, deformations, or degradation of object appearance over time when generating videos, leading to inconsistencies between video frames.

2. **Consistency Between Feature Space and Pixel Space**: Track4Gen observes a correlation between **appearance drift (pixel-space inconsistency)** and **tracking failures (feature-space inconsistency)**. By enforcing feature-space consistency during video generation, pixel-space consistency can be improved simultaneously.

3. **Joint Optimization Strategy**:
   - **Diffusion Loss**: Optimizes video generation quality
   - **Correspondence Loss**: Feature matching loss based on point tracking, ensuring feature consistency between video frames
   - Efficient fine-tuning using LoRA (Low-Rank Adaptation) on temporal modules

4. **Technical Highlights**:
   - Utilizes feature maps from the denoising process of video diffusion models for point tracking
   - Establishes consistency constraints by comparing tracking results between real and generated videos
   - Improvements based on Stable Video Diffusion (SVD)

![Track4Gen Overview](./track4gen.png)

## Video Diffusion Framework

This project builds a video diffusion training framework based on **Stable Video Diffusion (SVD)** and integrates various advanced training optimization techniques:

### Core Technology Stack

| Technology | Description |
|------------|-------------|
| **Stable Video Diffusion** | Base video diffusion model for high-quality video generation |
| **PyTorch Lightning** | High-level PyTorch training framework that simplifies distributed training |
| **DeepSpeed** | Deep learning optimization library developed by Microsoft, supporting ZeRO (Zero Redundancy Optimizer) memory optimization |
| **LoRA (Low-Rank Adaptation)** | Efficient parameter fine-tuning method that only trains low-rank adapters |
| **Flash Attention** | Efficient attention computation implementation that significantly reduces memory usage |
| **PEFT** | Parameter-Efficient Fine-Tuning library for LoRA adapter management |

### Memory Optimization Strategies

1. **DeepSpeed ZeRO Stage 2**: Partitions optimizer states across multiple GPUs to reduce memory pressure on individual GPUs
2. **CPU Offload**: Offloads optimizer states to CPU memory
3. **Gradient Accumulation**: Supports large batch training effects
4. **BF16 Mixed Precision**: Reduces memory usage and accelerates training
5. **VAE Chunked Decoding**: Reduces peak memory usage

### Training Features

- Supports **multi-GPU distributed training** (DDP / DeepSpeed)
- Supports **automatic resumption from checkpoints**, detecting the latest checkpoint automatically
- Supports **OOM automatic recovery**, automatically reducing batch size and retrying
- Supports **TensorBoard** and **Weights & Biases** logging
- Supports **automatic saving of LoRA and full model checkpoints**

## Environment Setup

### 1. Clone the Repository

```bash
git clone git@github.com:CallieLiu66/Video-Diffusion-Model-Track4Gen.git
```

### 2. Create Conda Environment

```bash
conda create -n track4gen python=3.10
conda activate track4gen
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: Flash Attention needs to be installed separately. Please refer to the [Flash Attention official documentation](https://github.com/Dao-AILab/flash-attention).

## Training Instructions

### Direct Python Training

```bash
python src/train.py --config train_config.yaml
```

### Bash Auto-Recovery Training (Recommended)

```bash
# Set environment variable
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6"  # Set available GPUs

# Run auto-recovery training script
bash train_shell.sh
```

`train_shell.sh` script features:
- Automatically detects the latest checkpoint and resumes training
- Monitors OOM errors, automatically reduces batch size and retries
- Cleans GPU memory to ensure stable training
- Supports automatic batch size reduction after 3 OOM retries

## Data Folder Structure

```
dataset/
├── videos/                          # Video files directory
│   ├── real_bear_s00000-seg0.mp4   # Training video files (MP4 format)
│   ├── real_bear_s00001-seg0.mp4
│   ├── real_bike-packing_s00000-seg0.mp4
│   └── ... 
│
├── tracks/                          # Point tracking data directory
│   ├── real_bear_s00000-seg0.pt    # PyTorch tensor files storing point tracking information
│   ├── real_bear_s00001-seg0.pt
│   └── ... 
│
└── 
```

### Data Description

| Folder/File | Count | Format | Description |
|-------------|-------|--------|-------------|
| `videos/` | n | `.mp4` | Training video files, resolution 320x576, 24 frames, 14fps |
| `tracks/` | n | `.pt` | Point tracking data, containing query points and tracking trajectories in PyTorch tensor format |

### Training Video Specifications

- **Resolution**: 320 × 576 (height × width)
- **Frames**: 24 frames
- **Frame Rate**: 14 FPS
- **Format**: MP4
- **Data Source**: Real videos processed from DAVIS dataset

## Configuration File Description

`train_config.yaml` contains complete training configuration:

```yaml
# Model settings
model_name: "stable-video-diffusion"
num_inference_steps: 25         # Inference/validation denoising steps

# Training strategy
precision: "bf16"              # Training precision
max_epochs: 1000               # Maximum training epochs
batch_size: 1                  # Batch size per GPU
accum_grad_steps: 4            # Gradient accumulation steps

# LoRA settings
lora_config:
  r: 32                        # LoRA rank
  lora_alpha: 32               # LoRA alpha
  target_modules: ["to_k", "to_q", "to_v", "to_out.0"]

# DeepSpeed settings
use_deepspeed: true
deepspeed_stage: 2             # ZeRO Stage 1/2/3
cpu_offload: true              # CPU offload for optimizer states
```

## Citation

If this project is helpful for your research, please cite the original Track4Gen paper:

```bibtex
@inproceedings{jeong2025track4gen,
  title={Track4Gen: Teaching Video Diffusion Models to Track Points Improves Video Generation},
  author={Jeong, Hyeonho and Huang, Chun-Hao P. and Ye, Jong Chul and Mitra, Niloy J. and Ceylan, Duygu},
  booktitle={CVPR},
  year={2025}
}
```

## License

This project is for academic research use only.
