# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## DeepSpeed Overview

DeepSpeed is a deep learning optimization library focused on extreme speed and scale for training and inference. It includes innovations like ZeRO (Zero Redundancy Optimizer), 3D parallelism, mixture-of-experts (MoE), and optimized inference kernels.

## Build and Development Commands

### Installation and Setup
```bash
# Install DeepSpeed from source
pip install -e .

# On Windows, build wheel
build_win.bat

# Install with specific features
pip install -e .[dev]              # Development dependencies
pip install -e .[1bit]             # 1-bit compression
pip install -e .[autotuning]       # Autotuning capabilities
pip install -e .[sparse_attn]      # Sparse attention
pip install -e .[all]              # All optional dependencies

# Check installation and compatibility
ds_report
```

### Testing
```bash
# Run unit tests (requires pytest-forked)
pytest --forked tests/unit/

# Run specific test file
pytest --forked tests/unit/path/to/test_file.py

# Run tests with specific markers
pytest --forked -m inference tests/unit/         # Inference tests only
pytest --forked -m sequential tests/unit/        # Sequential tests
pytest --forked -m nightly tests/unit/           # Nightly tests

# Run single test within a distributed test class
pytest --forked tests/unit/path/to/test.py::TestClass::test_method

# Use make target for quick unit testing
make test
```

**Important**: The `--forked` flag is required for CUDA functionality in distributed tests.

### Code Formatting and Linting
```bash
# Format code (auto-setup venv if needed)
make format

# Run pre-commit hooks manually
pre-commit run --files $(git diff --name-only master)

# Install pre-commit hooks
pre-commit install
```

Pre-commit runs automatically on `git commit` and includes:
- yapf (Python formatting)
- clang-format (C++/CUDA formatting)
- flake8 (linting)
- Custom checks for torch.distributed usage, licensing, and more

### Building C++/CUDA Extensions

DeepSpeed includes C++/CUDA operators (ops) that are JIT compiled by default using Torch's JIT extension loader.

```bash
# Control which ops are built with environment variables
DS_BUILD_OPS=1 pip install -e .                    # Pre-build all ops
DS_BUILD_OPS=0 pip install -e .                    # Disable pre-building (use JIT)
DS_BUILD_FUSED_ADAM=1 pip install -e .            # Build specific op
DS_BUILD_SPARSE_ATTN=0 DS_BUILD_OPS=1 pip install -e .  # Build all except sparse_attn

# Enable ninja for faster builds
DS_ENABLE_NINJA=1 pip install -e .
```

Available ops are defined in `op_builder/all_ops.py` and built from `csrc/` directory.

## High-Level Architecture

### Core Components

**1. Runtime Engine (`deepspeed/runtime/engine.py`)**
- `DeepSpeedEngine`: Main training engine that wraps user model
- Orchestrates forward/backward passes, optimization, and checkpointing
- Integrates optimizer, LR scheduler, and data pipeline
- Entry point: `deepspeed.initialize()` returns a `DeepSpeedEngine`

**2. ZeRO Optimizer (`deepspeed/runtime/zero/`)**
- **Stage 1**: Optimizer state partitioning across GPUs
- **Stage 2**: Optimizer state + gradient partitioning
- **Stage 3** (`stage3.py`): Optimizer state + gradient + parameter partitioning
- **ZeRO-Offload** (`parameter_offload.py`): Offload to CPU memory
- **ZeRO-Infinity**: NVMe offloading for extreme scale
- **ZeRO++** (`zeropp/`): Communication-optimized ZeRO with quantization

Related engines:
- **ZenFlow** (`deepspeed/runtime/zenflow/`): Stall-free offloading engine
- **SuperOffload** (`deepspeed/runtime/superoffload/`): Optimized offloading for superchips

**3. Parallelism Strategies**
- **Pipeline Parallelism** (`deepspeed/pipe/`, `deepspeed/runtime/pipe/`): Model split across stages
- **Tensor Parallelism** (`deepspeed/runtime/tensor_parallel/`): Layer-wise parallelism
- **Sequence Parallelism** (`deepspeed/sequence/`, `deepspeed/runtime/sequence_parallel/`): Long sequence handling with Ulysses and ALST
- **3D Parallelism**: Combines data, pipeline, and tensor parallelism

**4. Inference Engine (`deepspeed/inference/`)**
- `InferenceEngine`: Optimized inference with kernel fusion
- **V2 Stack** (`deepspeed/inference/v2/`): Next-gen inference with ragged batching
- Quantization support (INT4, INT8, FP6, ZeroQuant)
- Model injection and transformer layer replacement

**5. Mixture of Experts (MoE) (`deepspeed/moe/`)**
- `MoE` layer implementation with expert parallelism
- Sharded MoE for memory efficiency
- Top-K gating and load balancing

**6. Compression (`deepspeed/compression/`)**
- Progressive layer dropping
- Knowledge distillation
- Quantization (see also `deepspeed/ops/quantization/`)

**7. Accelerator Abstraction (`accelerator/`)**
- Hardware-agnostic interface for CUDA, ROCm, Intel Gaudi/XPU, NPU, etc.
- `get_accelerator()` returns the active accelerator
- Allows DeepSpeed to run on diverse hardware

**8. Communication (`deepspeed/comm/`)**
- Abstraction over torch.distributed
- Supports NCCL, MPI, and custom backends
- Collective operations and process groups

**9. Configuration (`deepspeed/runtime/config.py`)**
- JSON-based configuration system
- `DeepSpeedConfig` parses and validates configs
- See docs at deepspeed.ai/docs/config-json/

### Key Execution Flows

**Training Flow:**
1. User calls `deepspeed.initialize(model, optimizer, ...)`
2. Returns `DeepSpeedEngine` wrapping the model
3. Training loop: `engine.forward()` → `engine.backward()` → `engine.step()`
4. Engine coordinates ZeRO, pipeline, gradient accumulation, etc.

**Inference Flow:**
1. Call `deepspeed.init_inference(model, config=...)`
2. Returns model with injected optimized kernels
3. Or use `InferenceEngine` directly for v2 stack

**Distributed Launch:**
```bash
deepspeed [--num_gpus N] [--hostfile hostfile] training_script.py [script args]
```
Launcher is in `deepspeed/launcher/`.

## Project Structure

```
deepspeed/
├── __init__.py                    # Main API exports
├── runtime/
│   ├── engine.py                  # DeepSpeedEngine (core training engine)
│   ├── zero/                      # ZeRO optimizer implementations
│   │   ├── stage_1_and_2.py       # ZeRO stages 1&2
│   │   ├── stage3.py              # ZeRO stage 3
│   │   └── parameter_offload.py   # Offloading logic
│   ├── zenflow/                   # ZenFlow offloading engine
│   ├── superoffload/              # SuperOffload engine
│   ├── pipe/                      # Pipeline parallelism runtime
│   ├── tensor_parallel/           # Tensor parallelism
│   ├── sequence_parallel/         # Sequence parallelism runtime
│   ├── fp16/                      # FP16 mixed precision optimizers
│   ├── config.py                  # Configuration parsing
│   └── checkpoint_engine/         # Checkpointing logic
├── inference/
│   ├── engine.py                  # InferenceEngine
│   ├── v2/                        # Next-gen inference stack
│   └── quantization/              # Quantization for inference
├── ops/                           # Python wrappers for C++/CUDA ops
│   ├── transformer/               # Transformer kernels
│   ├── adam/                      # Fused Adam
│   ├── lamb/                      # Fused LAMB
│   └── sparse_attention/          # Sparse attention
├── moe/                           # Mixture of Experts
├── pipe/                          # PipelineModule (user-facing)
├── sequence/                      # Sequence parallelism layers
├── compression/                   # Compression utilities
├── module_inject/                 # Model injection for inference
├── comm/                          # Communication abstractions
├── checkpoint/                    # Checkpointing utilities
├── monitor/                       # Tensorboard/WandB integration
├── launcher/                      # Multi-node launcher
└── utils/                         # General utilities

csrc/                              # C++/CUDA source code
op_builder/                        # Build scripts for ops
accelerator/                       # Hardware abstraction layer
tests/
├── unit/                          # Unit tests (run with pytest --forked)
└── model/                         # End-to-end model tests
bin/                               # CLI tools (deepspeed, ds_report, etc.)
```

## Important Code Patterns

### Using ZeRO Stage 3
ZeRO-3 partitions parameters across GPUs. Parameters are gathered just-in-time during forward/backward:
- Check `ZeroParamStatus` in `deepspeed/runtime/zero/partition_parameters.py` for param states
- Use `GatheredParameters` context manager to access partitioned params
- Parameters have `.ds_id`, `.ds_tensor`, `.ds_status` attributes when managed by ZeRO-3

### Accelerator Abstraction
Always use `get_accelerator()` instead of directly calling `torch.cuda`:
```python
from deepspeed.accelerator import get_accelerator
device = get_accelerator().device_name()  # Returns 'cuda', 'xpu', 'hpu', etc.
```

### Distributed Testing
Tests use custom `DistributedTest` base class (in `tests/unit/common.py`) for multi-GPU tests:
- Set `world_size` class attribute for number of GPUs
- Use `@pytest.mark.sequential` for tests that can't run in parallel
- Use `@pytest.mark.world_size(N)` to override world size for specific tests

### Configuration
DeepSpeed configs are JSON dicts with keys like:
- `"train_batch_size"`, `"gradient_accumulation_steps"`
- `"optimizer"`: optimizer config
- `"scheduler"`: LR scheduler config
- `"zero_optimization"`: ZeRO stage and configs
- `"fp16"/"bf16"`: Mixed precision settings

Validate configs: `DeepSpeedConfig(config_dict)`

## Testing Strategy

- **Unit tests** (`tests/unit/`): Fast, focused tests
- **Model tests** (`tests/model/`): End-to-end convergence tests
- **Markers**: Use pytest markers to categorize tests (inference, sequential, nightly, etc.)
- **Distributed tests**: Custom harness using multiprocessing to spawn workers
- **CI/CD**: GitHub Actions workflows in `.github/workflows/`

Run quick iteration tests:
```bash
pytest --forked tests/unit/ -k "test_name"
```

## Common Operations

### Running Distributed Training Example
```bash
deepspeed --num_gpus=2 your_script.py --deepspeed --deepspeed_config ds_config.json
```

### Debugging Tips
- Set `CUDA_LAUNCH_BLOCKING=1` for synchronous CUDA ops
- Use `DS_DEBUG=1` for verbose DeepSpeed logs
- Check `ds_report` output for ops compatibility
- For ZeRO-3, print `.ds_status` to see parameter state

### Adding New Ops
1. Add C++/CUDA implementation in `csrc/`
2. Create builder in `op_builder/` (inherit from `OpBuilder`)
3. Add to `ALL_OPS` dict in `op_builder/all_ops.py`
4. Create Python wrapper in `deepspeed/ops/`
5. Add unit tests in `tests/unit/ops/`

### Commit Requirements
- Sign commits with `-s` flag: `git commit -s -m "message"`
- Pre-commit hooks must pass (yapf, flake8, clang-format, license checks)
- All unit tests should pass before PR
