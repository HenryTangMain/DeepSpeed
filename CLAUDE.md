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

## Detailed Architecture Analysis

### Architectural Overview

DeepSpeed uses a **modular, layered architecture** centered around the `DeepSpeedEngine` orchestrator. The design emphasizes:
- **Composition over inheritance**: Engine wraps models non-invasively
- **Hardware abstraction**: Single codebase runs on CUDA, XPU, HPU, NPU, etc.
- **Extension points**: Multiple plugin systems for customization
- **Performance focus**: JIT compilation, CUDA kernels, optimized communication

### Core Architectural Layers

#### 1. DeepSpeedEngine - Central Orchestrator
**File**: `deepspeed/runtime/engine.py` (4,220 lines)

The engine uses a **composition pattern** to wrap user models, adding distributed training capabilities without requiring model code changes:

```python
# User's simple interface
model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    optimizer=optimizer,
    config=config_dict
)

# Training loop remains simple
loss = model_engine(inputs)
model_engine.backward(loss)
model_engine.step()
```

**Key Responsibilities**:
- Forward/backward pass orchestration
- Gradient accumulation and synchronization
- ZeRO optimizer coordination
- Pipeline parallelism scheduling
- Checkpointing and monitoring

**Class Hierarchy**:
```
torch.nn.Module
  └── DeepSpeedEngine (base training engine)
       ├── PipelineEngine (adds pipeline parallelism)
       └── DeepSpeedHybridEngine (training + inference)
```

#### 2. ZeRO Optimizer Architecture
**Location**: `deepspeed/runtime/zero/`

Three-stage memory optimization system:

**Stage 1 & 2** (`stage_1_and_2.py`, 2,899 lines):
- Class: `DeepSpeedZeroOptimizer`
- Stage 1: Partitions optimizer states (momentum, variance) across GPUs
- Stage 2: Also partitions gradients
- Reduces memory linearly with number of GPUs

**Stage 3** (`stage3.py`, 3,306 lines):
- Class: `DeepSpeedZeroOptimizer_Stage3`
- Partitions parameters, gradients, AND optimizer states
- Just-in-time parameter gathering during forward/backward
- Enables trillion-parameter model training

**Key Design Pattern: Parameter Status Management**
```python
class ZeroParamStatus(Enum):
    AVAILABLE = 1      # Parameters fully present on GPU
    NOT_AVAILABLE = 2  # Parameters partitioned/offloaded
    INFLIGHT = 3       # Parameters being gathered
```

**Context Manager Pattern**:
```python
# Temporarily gather partitioned parameters
with GatheredParameters([param1, param2], modifier_rank=0):
    # Parameters are now fully available
    param1.data.copy_(new_values)
# Parameters automatically re-partitioned after context
```

**ZeRO-3 Parameter Attributes**:
- `.ds_id` - Unique parameter identifier
- `.ds_tensor` - Partitioned tensor storage
- `.ds_status` - Current availability status
- `.ds_shape` - Original shape before partitioning
- `.ds_numel` - Number of elements

**Related Engines**:
- **ZenFlow** (`runtime/zenflow/`) - Stall-free offloading with computation overlap
- **SuperOffload** (`runtime/superoffload/`) - Optimized for superchip architectures
- **ZeRO++** (`runtime/zero/zeropp/`) - Communication-optimized with quantization

#### 3. Hardware Abstraction Layer
**Location**: `accelerator/`

**Design Pattern**: Abstract Factory with hardware-specific implementations

**Architecture**:
```
DeepSpeedAccelerator (abstract base class)
  ├── CUDAAccelerator - NVIDIA GPUs
  ├── XPUAccelerator - Intel Data Center GPUs
  ├── HPUAccelerator - Intel Gaudi AI accelerators
  ├── NPUAccelerator - Huawei Ascend NPUs
  ├── MLUAccelerator - Cambricon MLUs
  ├── MPSAccelerator - Apple Silicon
  └── CPUAccelerator - CPU-only training
```

**Unified API** covering 50+ operations:
- Device management: `device_name()`, `set_device()`, `current_device()`
- Memory ops: `memory_allocated()`, `max_memory_allocated()`, `empty_cache()`
- Streams/events: `Stream()`, `Event()`, `synchronize()`
- RNG: `manual_seed()`, `get_rng_state()`, `set_rng_state()`
- Data types: `is_bf16_supported()`, `is_fp16_supported()`

**Zero-Overhead Design**: Methods forward directly to native implementations, avoiding performance penalties.

**Usage Pattern**:
```python
from deepspeed.accelerator import get_accelerator

# Hardware-agnostic code
device = get_accelerator().device_name()  # 'cuda', 'xpu', 'hpu', etc.
get_accelerator().synchronize()
tensor = tensor.to(get_accelerator().current_device())
```

#### 4. Communication Layer
**Location**: `deepspeed/comm/`

**Design Pattern**: Adapter pattern wrapping `torch.distributed`

**Key Features**:
- Drop-in replacement for `torch.distributed` API
- Supports NCCL, MPI, CCL (Intel), HCCL (Huawei) backends
- Communication logging and profiling hooks
- Process group management
- Gradual reduction and hierarchical collectives

**Architecture**:
```
deepspeed.comm (public API, compatible with torch.distributed)
  ├── TorchBackend - Wraps torch.distributed
  ├── CCLBackend - Intel Collective Communications Library
  └── Backend abstraction for future backends
```

**Usage**:
```python
from deepspeed import comm as dist

# Compatible with torch.distributed code
dist.init_distributed()
dist.all_reduce(tensor)
dist.all_gather(tensor_list, tensor)
```

#### 5. Parallelism Implementations

**Pipeline Parallelism** (`deepspeed/pipe/`, `runtime/pipe/`):
- **User API**: `PipelineModule` with `LayerSpec` building blocks
- **Runtime**: `PipelineEngine` extending `DeepSpeedEngine`
- **Schedules**: GPipe, 1F1B (one-forward-one-backward), Interleaved 1F1B
- **Topology**: `PipelineParallelGrid` for multi-dimensional parallelism

**Design Pattern: Specification-Based Layer Construction**
```python
layers = [
    LayerSpec(torch.nn.Linear, hidden_dim, hidden_dim),
    LayerSpec(torch.nn.ReLU),
    LayerSpec(CustomLayer, arg1, arg2, kwarg=value)
]
model = PipelineModule(layers=layers, num_stages=4)
```

Layers are instantiated on appropriate devices during construction, avoiding memory overhead.

**Tensor Parallelism** (`runtime/tensor_parallel/`):
- Lightweight config-based setup
- Integrates with inference engine
- Supports column and row parallelism

**Sequence Parallelism** (`sequence/`, `runtime/sequence_parallel/`):
- **Ulysses** (`ulysses_sp.py`, 67,438 lines) - Attention-based sequence splitting
- **ALST** - Adaptive Long Sequence Training
- Handles sequences too long for single GPU memory

#### 6. Inference Engine
**Location**: `deepspeed/inference/`

**Design Pattern**: Injection pattern for kernel replacement

**Components**:
- `InferenceEngine` (`engine.py`) - Main inference orchestrator
- **V2 Stack** (`v2/`) - Next-gen with ragged batching, better memory management
- Quantization (`quantization/`) - INT4, INT8, FP6, ZeroQuant support
- Module injection (`module_inject/`) - Replaces model layers with optimized kernels

**Injection Strategies**:
1. **Automatic injection**: DeepSpeed auto-detects transformer layers
2. **Policy-based**: User provides injection policy dict
3. **AutoTP**: Automatic tensor parallelism splitting

**Usage**:
```python
# Simple inference initialization
engine = deepspeed.init_inference(
    model=model,
    config={
        "replace_with_kernel_inject": True,
        "tensor_parallel": {"tp_size": 2},
        "dtype": torch.half
    }
)
```

**V2 Features**:
- Ragged batching for variable-length sequences
- Continuous batching for higher throughput
- Memory-efficient attention implementations

#### 7. Configuration System
**Location**: `deepspeed/runtime/config.py` (40,706 lines)

**Design**: Pydantic-based validation with extensive schema

**Key Classes**:
- `DeepSpeedConfig` - Main parser and validator
- `DeepSpeedConfigModel` - Pydantic base model
- Feature-specific configs: `DeepSpeedZeroConfig`, `DeepSpeedInferenceConfig`, etc.

**Pattern**: Configuration is validated at initialization and remains immutable, ensuring consistency throughout training.

**Configuration Hierarchy**:
```
DeepSpeedConfig
  ├── train_batch_size, gradient_accumulation_steps
  ├── optimizer (OptimizerConfig)
  ├── scheduler (SchedulerConfig)
  ├── zero_optimization (ZeroConfig)
  │   ├── stage (1, 2, or 3)
  │   ├── offload_optimizer, offload_param
  │   ├── overlap_comm, contiguous_gradients
  │   └── sub_group_size, reduce_bucket_size
  ├── fp16/bf16 (MixedPrecisionConfig)
  ├── activation_checkpointing
  ├── gradient_clipping
  └── communication_data_type
```

#### 8. Ops and JIT Compilation System
**Location**: `csrc/` (C++/CUDA), `op_builder/` (builders)

**Design Pattern**: Builder pattern with lazy JIT compilation

**Builder System**:
```
OpBuilder (abstract base)
  ├── CPUAdamBuilder
  ├── FusedAdamBuilder
  ├── TransformerBuilder
  ├── QuantizerBuilder
  └── 30+ more builders
```

**Each builder defines**:
- `sources()` - Returns list of C++/CUDA source files
- `include_paths()` - Header directories
- `cxx_args()` - Compilation flags
- `build()` - Compilation process
- `load()` - Module loading

**Compilation Strategies**:
1. **JIT (default)**: Compiled on first use, cached for future runs
2. **Pre-build**: `DS_BUILD_OPS=1 pip install -e .`
3. **Selective**: `DS_BUILD_FUSED_ADAM=1 DS_BUILD_SPARSE_ATTN=0 pip install -e .`

**Op Discovery**: `op_builder/all_ops.py` maintains `ALL_OPS` dict for dynamic discovery:
```python
ALL_OPS = {op.name: op for op in __op_builders__}
```

This allows runtime queries for available ops based on hardware and dependencies.

### Key Design Patterns

#### 1. Hook-Based Extension Points
Extensive use of PyTorch hooks throughout:
- **Forward/backward hooks**: ZeRO-3 parameter gathering/partitioning
- **Optimizer hooks**: Gradient processing and quantization
- **Module hooks**: Monitoring, profiling, activation checkpointing

#### 2. Lazy Initialization
Defers expensive operations until needed:
- Ops JIT-compiled on first use
- ZeRO-3 parameter partitioning at first forward pass
- Optimizer states created on-demand
- Communication groups initialized lazily

#### 3. Context Managers for State
Clean temporary state changes:
- `GatheredParameters(params)` - Gather ZeRO-3 parameters temporarily
- `unwrap_model_for_generation(model)` - Prepare for inference
- `deepspeed.zero.GatheredParameters(params, modifier_rank=0)` - Gather on specific rank
- `deepspeed.zero.Init(config)` - Deferred parameter initialization

#### 4. Factory Pattern for Extensibility
Multiple factory implementations:
- `create_checkpoint_engine(config)` - Swappable checkpoint backends
- Accelerator factory - Hardware-specific implementations
- `SDLoaderFactory` - State dict loader strategies

#### 5. Strategy Pattern
Swappable algorithm implementations:
- Checkpoint engines: Torch, Fast, Decoupled, DataStates, Nebula
- Pipeline schedules: GPipe, 1F1B, Interleaved
- Communication strategies: Ring, Tree, Hierarchical

### Checkpoint Engine Extensibility
**Location**: `deepspeed/runtime/checkpoint_engine/`

Multiple implementations for different use cases:
- **TorchCheckpointEngine** - Standard PyTorch save/load
- **FastCheckpointEngine** - Optimized for speed
- **DecoupledCheckpointEngine** - Separate save and load
- **DataStatesCheckpointEngine** - For data loader states
- **NebulaCheckpointEngine** - Nebula cloud storage integration

Users can implement custom engines by subclassing `CheckpointEngine`.

### Module Relationships and Data Flow

#### High-Level Training Flow:
```
User Script
    ↓
deepspeed.initialize(model, optimizer, config)
    ↓
DeepSpeedEngine.__init__()
    ├→ DeepSpeedConfig (parse and validate)
    ├→ Wrap model (possibly with ZeRO-3)
    ├→ Wrap optimizer (with ZeRO wrapper)
    ├→ Setup communication (process groups)
    ├→ Initialize accelerator (hardware abstraction)
    └→ Setup monitoring (TensorBoard/WandB)
    ↓
Training Loop:
    model_engine(inputs) → forward()
        ├→ ZeRO-3 gathers parameters (if stage 3)
        ├→ Forward pass
        └→ ZeRO-3 re-partitions parameters
    model_engine.backward(loss)
        ├→ Backward pass
        ├→ Gradient reduction (if not accumulating)
        └→ ZeRO gradient partitioning (if stage 2/3)
    model_engine.step()
        ├→ Gradient clipping
        ├→ Optimizer step
        ├→ LR scheduler step
        └→ Checkpointing (if configured)
```

#### High-Level Inference Flow:
```
User Script
    ↓
deepspeed.init_inference(model, config)
    ↓
InferenceEngine.__init__()
    ├→ Parse config
    ├→ Replace modules with optimized kernels
    │   ├→ Detect transformer layers
    │   ├→ Apply injection policy
    │   └→ Setup tensor parallelism
    ├→ Apply quantization (if enabled)
    └→ Setup CUDA graphs (if enabled)
    ↓
Inference:
    optimized_model(inputs)
        ├→ Optimized forward pass
        ├→ Fused kernels
        └→ Tensor parallel communication
```

## Detailed Call Flows

### 1. Training Initialization Call Flow

**Entry Point**: `deepspeed.initialize()`

```
User Code: deepspeed.initialize(model, optimizer, config_params, ...)
  ↓
deepspeed/__init__.py:initialize()
  ├→ deepspeed/runtime/config.py:DeepSpeedConfig.__init__(config_params)
  │   ├→ Parse JSON config or dict
  │   ├→ Validate all config parameters
  │   └→ Set defaults for missing values
  │
  ├→ Check for pipeline parallelism
  │   └→ If pipeline: deepspeed/runtime/pipe/engine.py:PipelineEngine()
  │
  └→ deepspeed/runtime/engine.py:DeepSpeedEngine.__init__()
      ├→ Store model, optimizer, config
      │
      ├→ _configure_distributed_model()
      │   ├→ deepspeed/comm/__init__.py:init_distributed()
      │   │   └→ Initialize torch.distributed or custom backend
      │   └→ Set world_size, rank, local_rank
      │
      ├→ _configure_zero_optimizer()
      │   ├→ Check config.zero_optimization.stage
      │   ├→ Stage 1/2: deepspeed/runtime/zero/stage_1_and_2.py:
      │   │             DeepSpeedZeroOptimizer(optimizer, config)
      │   │   ├→ Partition optimizer states across ranks
      │   │   ├→ Setup gradient reduction hooks
      │   │   └→ Register communication buffers
      │   │
      │   └→ Stage 3: deepspeed/runtime/zero/stage3.py:
      │                DeepSpeedZeroOptimizer_Stage3(model, config)
      │       ├→ deepspeed/runtime/zero/partition_parameters.py:
      │       │   Init(config_dict_or_path)
      │       │   ├→ Register pre-forward hooks for parameter gathering
      │       │   ├→ Register post-forward hooks for parameter release
      │       │   └→ Register pre-backward hooks
      │       │
      │       ├→ Partition parameters across ranks
      │       │   └→ For each parameter:
      │       │       ├→ Determine partition boundaries
      │       │       ├→ Extract local partition
      │       │       ├→ Attach .ds_id, .ds_tensor, .ds_status attributes
      │       │       └→ Replace param.data with partitioned data
      │       │
      │       └→ Setup gradient hooks for accumulation
      │
      ├→ _configure_fp16_optimizer() or _configure_bf16_optimizer()
      │   └→ Wrap optimizer with mixed precision logic
      │
      ├→ _configure_lr_scheduler(lr_scheduler)
      │   └→ Store or create learning rate scheduler
      │
      ├→ _configure_checkpointing()
      │   └→ deepspeed/runtime/checkpoint_engine/:
      │       create_checkpoint_engine(config)
      │       └→ Return appropriate checkpoint engine (Torch, Fast, etc.)
      │
      ├→ _configure_activation_checkpointing()
      │   └→ Setup gradient checkpointing if enabled
      │
      ├→ _configure_dataloader()
      │   └→ Setup distributed data sampler if provided
      │
      └→ _configure_monitor()
          └→ deepspeed/monitor/monitor.py:MonitorMaster()
              └→ Setup TensorBoard/WandB/CSV logging

Returns: (engine, optimizer, dataloader, lr_scheduler)
```

### 2. Training Step Call Flow (ZeRO-3)

**Entry Point**: `engine(inputs)` and `engine.backward(loss)`

```
Training Loop Iteration with ZeRO Stage 3:

# Forward Pass
engine(batch) or engine.forward(batch)
  ↓
deepspeed/runtime/engine.py:DeepSpeedEngine.forward(batch)
  ├→ Check if gradient accumulation boundary
  │   └→ Set no_sync context if not at boundary
  │
  ├→ Before forward: ZeRO-3 Pre-Forward Hooks Fire
  │   └→ deepspeed/runtime/zero/parameter_offload.py:
  │       PreBackwardFunction.forward()
  │       └→ For each module being executed:
  │           ├→ Check parameter status (ZeroParamStatus)
  │           ├→ If NOT_AVAILABLE:
  │           │   └→ _all_gather_params()
  │           │       ├→ Allocate buffer for full parameter
  │           │       ├→ deepspeed/comm:all_gather(param_partition)
  │           │       ├→ Reconstruct full parameter from gathered shards
  │           │       └→ Set status to AVAILABLE
  │           └→ Store in activation cache for backward
  │
  ├→ self.module.forward(batch)  # Actual model forward pass
  │   └→ User model executes with gathered parameters
  │
  └→ After forward: ZeRO-3 Post-Forward Hooks Fire
      └→ For each module:
          ├→ Free full parameter tensors
          ├→ Keep only local partition
          └→ Set status to NOT_AVAILABLE

Returns: loss

# Backward Pass
engine.backward(loss)
  ↓
deepspeed/runtime/engine.py:DeepSpeedEngine.backward(loss)
  ├→ Scale loss if using mixed precision
  │   └→ scaled_loss = loss * loss_scale
  │
  ├→ scaled_loss.backward()
  │   ├→ PyTorch autograd begins backward pass
  │   │
  │   ├→ Before each module backward: ZeRO-3 Pre-Backward Hooks Fire
  │   │   └→ deepspeed/runtime/zero/parameter_offload.py:
  │   │       PreBackwardFunction.backward()
  │   │       ├→ _all_gather_params() again for backward
  │   │       │   └→ Gather full parameters needed for gradient computation
  │   │       └→ Set status to AVAILABLE
  │   │
  │   ├→ Compute gradients for module
  │   │
  │   └→ After each module backward: ZeRO-3 Post-Backward Hooks Fire
  │       └→ deepspeed/runtime/zero/stage3.py:
  │           _post_backward_hook()
  │           ├→ Partition gradients across ranks
  │           │   ├→ Extract local gradient partition
  │           │   └→ Free full gradient tensors
  │           ├→ If gradient accumulation boundary:
  │           │   └→ deepspeed/comm:reduce_scatter(full_grad)
  │           │       └→ Each rank gets its partition of reduced gradient
  │           └→ Free full parameters, keep only partition
  │
  └→ If using gradient clipping:
      └→ Clip gradients (with special handling for partitioned grads)

# Optimizer Step
engine.step()
  ↓
deepspeed/runtime/engine.py:DeepSpeedEngine.step()
  ├→ Check if gradient accumulation complete
  │   └→ If not: return early (skip optimizer step)
  │
  ├→ self.optimizer.step()  # ZeRO optimizer
  │   └→ deepspeed/runtime/zero/stage3.py:
  │       DeepSpeedZeroOptimizer_Stage3.step()
  │       ├→ Unscale gradients if mixed precision
  │       │   └→ Check for inf/nan, adjust loss scale
  │       │
  │       ├→ For each parameter group:
  │       │   ├→ Get local partition of parameters
  │       │   ├→ Get local partition of gradients
  │       │   ├→ Get local partition of optimizer states
  │       │   │   └→ (momentum, variance - already partitioned)
  │       │   │
  │       │   └→ self.optimizer.step()  # Base optimizer (Adam, etc.)
  │       │       └→ Update local partition only
  │       │           param_partition = param_partition - lr * gradient_partition
  │       │
  │       └→ Zero gradients for next iteration
  │
  ├→ self.lr_scheduler.step()
  │   └→ Update learning rate
  │
  └→ If at checkpoint step:
      └→ self.save_checkpoint(save_dir, tag)
```

### 3. ZeRO-3 Parameter Gathering Detailed Flow

**Entry Point**: Pre-forward/backward hooks

```
_all_gather_params(params, modifier_rank=None)
  ↓
deepspeed/runtime/zero/partition_parameters.py
  ├→ For each param in params:
  │   ├→ Check if param.ds_status == ZeroParamStatus.NOT_AVAILABLE
  │   ├→ If already AVAILABLE: skip
  │   │
  │   └→ If NOT_AVAILABLE:
  │       ├→ Set status to INFLIGHT
  │       │
  │       ├→ Calculate full parameter size
  │       │   └→ full_numel = param.ds_numel (stored during init)
  │       │
  │       ├→ Allocate buffer for full parameter
  │       │   └→ full_param = torch.empty(param.ds_shape, device=device)
  │       │
  │       ├→ Prepare for all-gather
  │       │   ├→ world_size = dist.get_world_size()
  │       │   ├→ partition_size = full_numel // world_size
  │       │   └→ Create output tensor list for all_gather
  │       │
  │       ├→ deepspeed/comm:all_gather_base(
  │       │     output_tensor=full_param,
  │       │     input_tensor=param.ds_tensor,  # local partition
  │       │     group=param.ds_process_group
  │       │   )
  │       │   └→ Underlying NCCL all-gather operation
  │       │       ├→ Each rank sends its partition
  │       │       └→ All ranks receive full parameter
  │       │
  │       ├→ Replace param.data with gathered full_param
  │       │   └→ param.data = full_param
  │       │
  │       └→ Set status to AVAILABLE
  │
  └→ Parameters now ready for forward/backward computation

_partition_params(params)
  ↓
deepspeed/runtime/zero/partition_parameters.py
  └→ For each param in params:
      ├→ Free full parameter tensor
      ├→ Restore partitioned view: param.data = param.ds_tensor
      └→ Set status to NOT_AVAILABLE
```

### 4. Inference Initialization Call Flow

**Entry Point**: `deepspeed.init_inference()`

```
User Code: deepspeed.init_inference(model, config)
  ↓
deepspeed/__init__.py:init_inference(model, config)
  ├→ Parse config dict
  │   ├→ Extract tensor_parallel settings
  │   ├→ Extract quantization settings
  │   ├→ Extract injection settings
  │   └→ Extract checkpoint path
  │
  ├→ Load checkpoint if provided
  │   └→ Load state dict into model
  │
  ├→ Check if model has supported architecture
  │   └→ deepspeed/module_inject/replace_policy.py:
  │       get_replace_policy(model_type)
  │       └→ Returns policy for replacing layers
  │
  └→ deepspeed/inference/engine.py:InferenceEngine.__init__()
      ├→ Store model and config
      │
      ├→ Setup tensor parallelism if requested
      │   └→ deepspeed/comm:init_distributed()
      │       ├→ Create tensor parallel process group
      │       └→ Store tp_rank, tp_world_size
      │
      ├→ Apply quantization if enabled
      │   └→ deepspeed/inference/quantization/:
      │       quantize_model(model, config)
      │       ├→ For each linear layer:
      │       │   ├→ Quantize weights (INT4/INT8/FP6)
      │       │   ├→ Store scales and zero points
      │       │   └→ Replace layer with quantized version
      │       └→ Setup quantized inference kernels
      │
      ├→ Inject optimized kernels
      │   └→ deepspeed/module_inject/replace_module.py:
      │       replace_transformer_layer(model, policy, config)
      │       │
      │       ├→ Identify transformer layers in model
      │       │   └→ Walk module tree, match against policy
      │       │
      │       ├→ For each transformer layer:
      │       │   ├→ Extract existing weights
      │       │   │   ├→ Q, K, V projection weights
      │       │   │   ├→ Output projection weights
      │       │   │   ├→ MLP weights (FC1, FC2)
      │       │   │   └→ Layer norm parameters
      │       │   │
      │       │   ├→ Create DeepSpeed optimized layer
      │       │   │   └→ deepspeed/ops/transformer/inference/:
      │       │   │       DeepSpeedTransformerInference(config)
      │       │   │       ├→ Load CUDA kernels
      │       │   │       │   └→ Load from op_builder or JIT compile
      │       │   │       ├→ Setup fused operations
      │       │   │       │   ├→ Fused QKV projection
      │       │   │       │   ├→ Fused attention
      │       │   │       │   └→ Fused MLP
      │       │   │       └→ Setup tensor parallelism if enabled
      │       │   │           ├→ Partition attention heads
      │       │   │           └→ Partition MLP weights
      │       │   │
      │       │   ├→ Copy weights to new layer
      │       │   │   └→ If tensor parallel: partition weights
      │       │   │
      │       │   └→ Replace original layer with optimized layer
      │       │       └→ setattr(parent_module, name, new_layer)
      │       │
      │       └→ Return modified model
      │
      ├→ Setup CUDA graphs if enabled
      │   └→ Warm up model and capture compute graph
      │
      └→ Return wrapped model

Returns: InferenceEngine (callable as model)
```

### 5. Pipeline Parallelism Call Flow

**Entry Point**: `PipelineModule` construction and training

```
# Model Definition
model = PipelineModule(layers=[LayerSpec(...), ...], num_stages=4)
  ↓
deepspeed/pipe/module.py:PipelineModule.__init__()
  ├→ Determine stage assignment for layers
  │   ├→ Calculate layers per stage: len(layers) // num_stages
  │   └→ Assign contiguous layer ranges to each stage
  │
  ├→ Build only layers for current stage
  │   └→ For each LayerSpec in my_layers:
  │       ├→ LayerSpec.build()
  │       │   └→ Instantiate layer on current device
  │       └→ Add to self._layer_specs
  │
  └→ Store partition info (stage_id, num_stages)

# Training Initialization
engine, _, _, _ = deepspeed.initialize(model=model, ...)
  ↓
deepspeed/__init__.py:initialize()
  ├→ Detect PipelineModule
  └→ deepspeed/runtime/pipe/engine.py:PipelineEngine.__init__()
      ├→ Call DeepSpeedEngine.__init__() (base setup)
      │
      ├→ Create PipelineParallelGrid
      │   └→ deepspeed/runtime/pipe/topology.py:
      │       PipelineParallelGrid(topology)
      │       ├→ Setup stage ranks and data parallel groups
      │       ├→ Create communication topology
      │       └→ Determine prev_stage and next_stage for P2P
      │
      ├→ Initialize pipeline buffers
      │   ├→ Input buffers for receiving from prev stage
      │   ├→ Output buffers for sending to next stage
      │   └→ Gradient buffers for backward pass
      │
      ├→ Select pipeline schedule
      │   └→ deepspeed/runtime/pipe/schedule.py:
      │       TrainSchedule(micro_batches, stages, stage_id)
      │       ├→ PipeSchedule (base class)
      │       ├→ TrainSchedule (GPipe schedule)
      │       └→ DataParallelSchedule (1F1B schedule)
      │
      └→ Setup activation checkpointing for pipeline

# Training Step
engine.train_batch(data_iter)
  ↓
deepspeed/runtime/pipe/engine.py:PipelineEngine.train_batch()
  ├→ Load micro_batches from data_iter
  │   └→ Split batch into micro_batches for pipeline
  │
  ├→ Execute pipeline schedule
  │   └→ self.schedule.steps() yields pipeline instructions
  │       │
  │       ├→ Instruction: LoadMicroBatch(buffer_id)
  │       │   └→ Load next micro-batch into input buffer
  │       │
  │       ├→ Instruction: ForwardPass(buffer_id)
  │       │   └→ _exec_forward_pass(buffer_id)
  │       │       ├→ If stage > 0:
  │       │       │   └→ recv_forward()
  │       │       │       └→ deepspeed/comm:recv(
  │       │       │             tensor, src=prev_stage_rank)
  │       │       │
  │       │       ├→ Forward through my stage's layers
  │       │       │   └→ self.module.forward(inputs)
  │       │       │
  │       │       ├→ If stage < num_stages-1:
  │       │       │   └→ send_forward()
  │       │       │       └→ deepspeed/comm:send(
  │       │       │             activation, dst=next_stage_rank)
  │       │       │
  │       │       └→ If final stage:
  │       │           └→ Compute loss, store for backward
  │       │
  │       ├→ Instruction: BackwardPass(buffer_id)
  │       │   └→ _exec_backward_pass(buffer_id)
  │       │       ├→ If final stage:
  │       │       │   └→ loss.backward()
  │       │       │
  │       │       ├→ If stage < num_stages-1:
  │       │       │   └→ recv_backward()
  │       │       │       └→ deepspeed/comm:recv(
  │       │       │             grad_output, src=next_stage_rank)
  │       │       │
  │       │       ├→ Backward through my stage's layers
  │       │       │   └→ Compute gradients
  │       │       │
  │       │       └→ If stage > 0:
  │       │           └→ send_backward()
  │       │               └→ deepspeed/comm:send(
  │       │                     grad_input, dst=prev_stage_rank)
  │       │
  │       └→ Instruction: ReduceGrads()
  │           └→ Aggregate gradients across data parallel ranks
  │               └→ deepspeed/comm:all_reduce(grads, group=dp_group)
  │
  └→ Optimizer step after all micro-batches complete
      └→ self.optimizer.step()
```

### 6. Communication Backend Call Flow

**Entry Point**: Collective operations

```
# Example: All-Reduce Operation
deepspeed/comm:all_reduce(tensor, op, group)
  ↓
deepspeed/comm/__init__.py:all_reduce()
  ├→ Get active backend
  │   └→ cdb = get_backend(group)
  │       └→ Returns TorchBackend or CCLBackend instance
  │
  ├→ Apply communication logging hooks if enabled
  │   └→ Record operation for profiling
  │
  ├→ cdb.all_reduce(tensor, op, group)
  │   └→ For TorchBackend:
  │       └→ deepspeed/comm/torch.py:all_reduce()
  │           └→ torch.distributed.all_reduce(tensor, op, group)
  │               └→ NCCL all-reduce kernel
  │                   ├→ Ring algorithm or tree algorithm
  │                   ├→ Each rank sends/receives partial results
  │                   └→ All ranks end with reduced result
  │
  └→ Log communication stats if profiling enabled

# All-Gather (used by ZeRO-3)
deepspeed/comm:all_gather(tensor_list, tensor, group)
  ↓
deepspeed/comm/__init__.py:all_gather()
  ├→ Get backend
  ├→ cdb.all_gather(tensor_list, tensor, group)
  │   └→ torch.distributed.all_gather(tensor_list, tensor, group)
  │       └→ NCCL all-gather
  │           ├→ Each rank contributes its tensor
  │           └→ All ranks receive list of all tensors
  │
  └→ Return gathered tensors

# Reduce-Scatter (used by ZeRO-3 gradient reduction)
deepspeed/comm:reduce_scatter(output, input_list, group)
  ↓
deepspeed/comm/__init__.py:reduce_scatter()
  └→ cdb.reduce_scatter(output, input_list, group)
      └→ torch.distributed.reduce_scatter(output, input_list, group)
          └→ NCCL reduce-scatter
              ├→ Reduce chunks across all ranks
              └→ Scatter results: each rank gets one chunk
```

### 7. Checkpoint Save/Load Call Flow

**Entry Point**: `engine.save_checkpoint()` / `engine.load_checkpoint()`

```
# Save Checkpoint
engine.save_checkpoint(save_dir, tag="step100")
  ↓
deepspeed/runtime/engine.py:save_checkpoint()
  ├→ Create checkpoint directory
  │   └→ checkpoint_dir = f"{save_dir}/{tag}"
  │
  ├→ Get checkpoint engine
  │   └→ self.checkpoint_engine (created during init)
  │
  ├→ Prepare state dict
  │   ├→ If ZeRO-3:
  │   │   └→ deepspeed/runtime/zero/stage3.py:
  │   │       _gather_state_dict()
  │   │       ├→ Temporarily gather all partitioned parameters
  │   │       │   └→ with GatheredParameters(all_params):
  │   │       │       └→ model.state_dict()
  │   │       └→ Gather optimizer states
  │   │
  │   ├→ Model state: self.module.state_dict()
  │   ├→ Optimizer state: self.optimizer.state_dict()
  │   ├→ LR scheduler state: self.lr_scheduler.state_dict()
  │   ├→ Training metadata: step, epoch, loss_scaler
  │   └→ RNG states: torch.get_rng_state(), cuda.get_rng_state()
  │
  └→ self.checkpoint_engine.save(state_dict, checkpoint_dir)
      └→ deepspeed/runtime/checkpoint_engine/torch_checkpoint_engine.py:
          TorchCheckpointEngine.save()
          ├→ If rank 0:
          │   ├→ torch.save(model_state, f"{dir}/model.pt")
          │   ├→ torch.save(optimizer_state, f"{dir}/optimizer.pt")
          │   └→ Save metadata JSON
          └→ Synchronize all ranks

# Load Checkpoint
engine.load_checkpoint(load_dir, tag="step100")
  ↓
deepspeed/runtime/engine.py:load_checkpoint()
  ├→ checkpoint_dir = f"{load_dir}/{tag}"
  │
  ├→ self.checkpoint_engine.load(checkpoint_dir)
  │   └→ TorchCheckpointEngine.load()
  │       ├→ Load metadata to determine what's available
  │       ├→ model_state = torch.load(f"{dir}/model.pt")
  │       └→ optimizer_state = torch.load(f"{dir}/optimizer.pt")
  │
  ├→ Load into model
  │   ├→ If ZeRO-3:
  │   │   └→ deepspeed/runtime/zero/stage3.py:
  │   │       _load_state_dict_into_model()
  │   │       ├→ Partition loaded parameters
  │   │       └→ Load partitions into param.ds_tensor
  │   └→ Else:
  │       └→ self.module.load_state_dict(model_state)
  │
  ├→ Load optimizer state
  │   └→ self.optimizer.load_state_dict(optimizer_state)
  │
  ├→ Restore RNG states
  │   ├→ torch.set_rng_state(rng_state)
  │   └→ cuda.set_rng_state(cuda_rng_state)
  │
  └→ Return loaded metadata (step, epoch, etc.)
```

### Testing Architecture
**Location**: `tests/unit/`

**Custom Distributed Test Harness**:
- `DistributedTest` base class spawns multiple processes
- Each process gets unique rank and local rank
- Supports 1-8 GPUs per test via `world_size` attribute

**Markers for Test Organization**:
```python
@pytest.mark.sequential      # Run alone, not in parallel
@pytest.mark.inference       # Inference-related tests
@pytest.mark.world_size(4)   # Override default GPU count
@pytest.mark.nightly         # Long-running tests
```

**Test Execution**:
```bash
# Distributed test with forked processes (required for CUDA)
pytest --forked tests/unit/test_file.py::TestClass::test_method
```

### Architectural Strengths

1. **Modularity**: Clear boundaries between training, inference, communication, hardware
2. **Extensibility**: Multiple plugin points (optimizers, checkpointers, injection policies)
3. **Hardware Portability**: Single codebase supports 7+ accelerator types
4. **Backward Compatibility**: Maintains torch.distributed API compatibility
5. **Progressive Enhancement**: Features can be enabled incrementally via config
6. **Performance**: JIT compilation, fused kernels, optimized communication
7. **Developer Experience**: Simple API (`deepspeed.initialize()`) with powerful internals
8. **Testing Infrastructure**: Robust distributed testing framework
9. **Non-Invasive**: Wraps user models without requiring code changes
10. **Configuration-Driven**: JSON configs enable reproducibility and experimentation

### Architectural Trade-offs

**Strengths**:
- Comprehensive feature set covering training and inference
- Highly optimized for large-scale distributed training
- Extensive hardware support

**Complexity Considerations**:
- Large codebase (40K+ line config file) requires careful navigation
- Multiple parallelism strategies can be complex to combine
- JIT compilation adds first-run overhead
- ZeRO-3 parameter status management requires understanding for debugging

**Design Philosophy**: Optimize for scale and performance while maintaining simple user interface.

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
