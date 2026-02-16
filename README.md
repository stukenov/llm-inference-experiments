# LLM Inference Experiments

A collection of experiments with large language model inference using various open-source models including Gemma-7B, GPT-NeoX-20B, and GPT-J-6B.

## Overview

This repository contains practical implementations and scripts for running inference with different large language models. The experiments demonstrate various approaches to working with these models, from using the Hugging Face Transformers library to native implementations with ggml.

## Models

### Gemma-7B
Google's Gemma-7B instruction-tuned model implementation using the Hugging Face Transformers library.

**File**: `gemma.py`

### GPT-NeoX-20B
EleutherAI's 20-billion parameter autoregressive Transformer model implementation.

**File**: `neoix.py`

### GPT-J-6B
EleutherAI's GPT-J-6B model with both a Jupyter notebook implementation and a native ggml-based approach.

**Files**:
- `inference_with_gpt_j_6b.py` - Interactive Jupyter notebook implementation
- `gpt-j.sh` - Shell script for running GPT-J using ggml

## Requirements

### Python Dependencies
```bash
pip install torch transformers ipywidgets
```

### System Requirements
- **Gemma-7B**: Requires GPU with sufficient VRAM
- **GPT-NeoX-20B**: Requires GPU with ~40GB VRAM or model quantization
- **GPT-J-6B**:
  - Python version: GPU recommended
  - ggml version: Requires 16GB of CPU RAM and 12GB disk space

## Usage

### Gemma-7B
```bash
python gemma.py
```

### GPT-NeoX-20B
```bash
python neoix.py
```

### GPT-J-6B (Python/Jupyter)
```bash
python inference_with_gpt_j_6b.py
```

### GPT-J-6B (ggml)
```bash
bash gpt-j.sh
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions, issues, and feature requests are welcome. Feel free to check the issues page if you want to contribute.
