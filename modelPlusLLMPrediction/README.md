# MIL SHIELD - Military Network Security System

## Overview

MIL SHIELD is an intelligent network security system that combines traditional machine learning models (Random Forest, Autoencoder) with Large Language Model (LLM) reasoning to make security decisions about network events.

## Features

- **Multi-layered Security Analysis**: Combines deterministic policy rules with AI reasoning
- **Local LLM Support**: Uses transformers with CUDA acceleration for real-time inference
- **Flexible Decision Making**: Block IP, Quarantine, Escalate to Commander, or Ignore
- **Quantized Models**: Supports 4-bit quantization for memory efficiency
- **Real-time Processing**: CUDA-accelerated inference on RTX 4050

## System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Preprocessor  │ -> │  Policy Engine  │ -> │ Decision Maker  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                        │
                                v                        v
                       ┌─────────────────┐    ┌─────────────────┐
                       │ Thresholds.yaml │    │   LLM Agent     │
                       └─────────────────┘    └─────────────────┘
                                                        │
                                                        v
                                               ┌─────────────────┐
                                               │ DialoGPT Model  │
                                               │   (CUDA + 4bit) │
                                               └─────────────────┘
```

## Installation & Setup

### Prerequisites
- Python 3.12+
- NVIDIA GPU with CUDA support
- Windows 10/11

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/mohitksahu/NextechHackathon1.0---LLM.git
   cd NextechHackathon1.0---LLM
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Usage

**Process a single event from file:**
```bash
python src/main.py --file data/test/sample_input.json
```

**Process event from stdin:**
```bash
cat data/test/sample_input.json | python src/main.py --stdin
```

### Configuration

#### LLM Configuration (`configs/llm_config.yaml`)
```yaml
mode: local                           # "mock" or "local"
model_name: microsoft/DialoGPT-medium # Model to use
quantization: q4_0                    # 4-bit quantization
local_runtime: transformers           # Runtime library
context_window: 2048                  # Max tokens
```

#### Policy Thresholds (`configs/thresholds.yaml`)
```yaml
rf_block_confidence: 0.95      # Random Forest block threshold
rf_quarantine_confidence: 0.70 # Random Forest quarantine threshold
ae_block_score: 0.85          # Autoencoder block threshold
ae_quarantine_score: 0.40     # Autoencoder quarantine threshold
```

### Test the System

Run comprehensive tests:
```bash
python test_system.py
```

## Input Format

Events should be JSON objects with this structure:

```json
{
  "event_id": "evt_001",
  "timestamp": "2025-09-20T12:30:45Z",
  "src_ip": "192.168.1.100",
  "dst_ip": "10.0.0.50",
  "rf": {
    "label": "malware_c2",
    "confidence": 0.85
  },
  "ae": {
    "anomaly_score": 0.65
  },
  "event_history": [
    {
      "event": "failed_login",
      "count": 5,
      "timestamp": "2025-09-20T12:25:00Z"
    }
  ],
  "meta": {
    "packet_size": 1024,
    "protocol": "TCP",
    "port": 443
  }
}
```

## Output Format

Decisions are returned as JSON:

```json
{
  "action": "Block IP",
  "target": "192.168.1.100", 
  "reason": "High-confidence malware_c2 (0.85) and AE score 0.65; active attack indicators."
}
```

### Possible Actions
- **Block IP**: Immediate threat, block all traffic
- **Quarantine**: Suspicious activity, isolate for investigation
- **Escalate to Commander**: Ambiguous case requiring human review
- **Ignore**: Benign activity, no action needed

## Decision Logic

1. **Deterministic Policy First**: Check thresholds for immediate decisions
2. **LLM Reasoning**: For ambiguous cases, use AI analysis
3. **Fallback**: Default to escalation if uncertain

## Performance

- **Model Loading**: ~30 seconds initial load
- **Inference Speed**: ~1-2 seconds per decision
- **Memory Usage**: ~2GB VRAM with 4-bit quantization
- **CUDA Acceleration**: Full GPU utilization on RTX 4050

## Model Options

### Lightweight Models (< 1GB)
- `microsoft/DialoGPT-small`
- `distilgpt2`
- `gpt2`

### Standard Models (1-3GB)
- `microsoft/DialoGPT-medium` (current)
- `microsoft/DialoGPT-large`

### Advanced Models (4GB+)
- `HuggingFaceH4/zephyr-7b-beta`
- `mistralai/Mistral-7B-Instruct-v0.1`

## Development

### Project Structure
```
├── src/
│   ├── core/              # Core processing logic
│   │   ├── preprocessor.py
│   │   ├── policy_engine.py
│   │   ├── llm_agent.py
│   │   └── decision_maker.py
│   ├── network_io/        # I/O operations
│   │   └── logger.py
│   ├── utils/             # Utility functions
│   └── main.py           # Entry point
├── configs/              # Configuration files
├── data/test/           # Test data
├── logs/                # Output logs
└── models/              # Model storage (auto-created)
```

### Running Tests
```bash
python -m pytest src/tests/
```

## Troubleshooting

### Common Issues

**CUDA not available:**
```bash
python check.py  # Run CUDA check
```

**Model loading fails:**
- Check internet connection
- Verify VRAM availability (>2GB recommended)
- Try smaller model in config

**Import errors:**
- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

1. Fork the repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Create Pull Request

## Acknowledgments

- Hugging Face Transformers
- PyTorch Team
- Microsoft DialoGPT
- NextechHackathon1.0 Team
