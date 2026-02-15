# LLM Finetuning with Docker

This container provides an environment for running various LLM finetuning scripts:
- `SFT.py`: Supervised Fine-Tuning
- `CPT.py`: Continued Pre-Training
- `DPO.py`: Direct Preference Optimization
- `ORPO.py`: Optimized Response Preference Optimization

## Prerequisites

- Docker
- NVIDIA Container Toolkit (for GPU support)
- Sufficient disk space for models and datasets

## Building the Image

```bash
docker build -t llm-trainer .
```

## Running Training Jobs

### Basic Usage

```bash
docker run --gpus all -v $(pwd)/data:/data llm-trainer python SFT.py --help
```

### Example: Running SFT with Custom Dataset

1. Place your dataset in `./data` directory
2. Run training:

```bash
# Create output directory
mkdir -p outputs

# Run training
docker run --gpus all \
  -v $(pwd)/data:/data \
  -v $(pwd)/outputs:/app/outputs \
  llm-trainer \
  python SFT.py \
  --model_name unsloth/llama-3-8b \
  --dataset /data/your_data.json \
  --output_dir /app/outputs
```

## Volume Mounts

- `/data`: Mount your dataset directory here
- `/app/outputs`: Mount output directory here to save models and logs

## Environment Variables

You can pass environment variables using `-e`:

```bash
docker run --gpus all -e HF_TOKEN=your_token_here llm-trainer ...
```

## Common Issues

1. **CUDA Out of Memory**: Reduce batch size or sequence length
2. **Permission Issues**: Use `--user $(id -u):$(id -g)` if needed
3. **Dataset Not Found**: Check volume mount paths and dataset location
