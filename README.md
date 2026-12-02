# magnetar-component-nemotron

## Purpose

A WebAssembly Component implementing the NVIDIA Nemotron model families for the
[Magnetar](https://github.com/astorise/Magnetar) local AI Runtime. It will
supply prefill/decode graph semantics for Nemotron-compatible Model Artifacts
through the Runtime's Model Component contract, without ever selecting a
Provider, Device, or receiving native Runtime handles -- per Magnetar's
architectural invariants (Components request Capabilities, not Providers
or Devices).

## Status

The Rust library validates a Nemotron-H hybrid layer pattern and implements a
standalone float32 Mamba-2 mixer reference, including projections, causal
convolution, grouped recurrent state and gated normalization. Tests compare a
synthetic small mixer with the pinned NVIDIA PyTorch code, across full prefill,
cached decoding and chunked continuation, with separate convolution and SSM
states, reset and failure rollback. The mixer remains a standalone reference:
checkpoint loading and complete inference are not implemented. No Nemotron
checkpoint is yet runnable in Magnetar.

An experimental `model-component-graph@1.15.0` producer constructs ordered
Mamba-2, non-RoPE attention, dense ReLU-squared and routed MoE blocks. Mamba's
convolution and SSM have separate Runtime-owned recurrent slots; attention has
separate KV resources. This f32 graph profile explicitly requires the Nano bias
flags, sigmoid routing with correction bias, one selected group, normalized
expert weights and an ungated shared expert. Other declared features fail
closed. A companion Magnetar Component-engine test executes a tiny mixed
configuration and compares full prefill, four cached decode steps, logits,
recurrent state and KV history with pinned PyTorch primitives. It does not
establish checkpoint ingestion, full-checkpoint numerical equivalence, native
BF16 or GPU support.

The pinned NVIDIA `NemotronHBlock` does not forward its cache to attention.
The experimental graph instead supplies causal attention history explicitly;
therefore its cached behavior is not claimed to match that whole-model source.
The exact reference profile must be settled and independently compared before
the graph is qualified. Its logical weight names are graph-facing names and
require an ingestion path to transpose or combine checkpoint tensors as needed.

For the pinned Nano configuration, the library also plans the portable f32
Mamba-2 mixer's input/output shapes and checkpoint weight transformations. Its
weight names, shapes and mixed BF16/F32 dtypes were checked for all 23 Mamba
layers against 12 real Safetensors headers. Initialization time-step bounds are kept distinct
from inference clamping; the pinned default scan has no upper clamp. This plan
does not load weights or qualify BF16 execution.

A separate metadata-only plan maps the checkpoint's 6,243 tensor names onto
the experimental graph's 401 logical weights, including transposes and the
column packing of individual routed experts. The names are checked against the
pinned checkpoint index. Mamba shapes and dtypes are checked against all 184
previously audited mixer entries; attention and MoE shapes are checked against
representative headers and the pinned model definitions. Storage dtypes for
the remaining graph weights are intentionally left unverified and must be
read from authorized headers. The plan allocates no packed tensors and does
not implement a loader or qualify the full checkpoint.

The parser recognizes `M` (Mamba-2), `*` (attention), `-` (dense MLP) and
`E` (MoE), and tests the factual 52-layer layout of NVIDIA's Nemotron-3 Nano
checkpoint. At the cited revision, that checkpoint's pattern contains `E`,
although its bundled `configuration_nemotron_h.py` appears to exclude `E` in
its pattern validation. NVIDIA's model code has an MoE branch and a newer
NVIDIA configuration explicitly maps `E` to MoE. Parsing the published layout
here does not claim that this upstream configuration loads successfully.

## What this family needs

What sets this family apart from the generic decoder block
`components/qwen` and `components/llama` already implement, each to be
checked against the exact pinned checkpoint's `config.json` before it is
implemented:

- Nemotron-4 / Minitron checkpoints use a non-gated MLP with a squared-ReLU activation and LayerNorm (with a `1 + weight` scale) rather than RMSNorm, and rotate only part of each head (partial rotary embedding): an activation, a normalization and a RoPE coverage the current graph contract does not express.
- Llama-Nemotron checkpoints are Llama-derived but architecture-searched: blocks can differ per layer (some attention-free or with a narrower MLP), so the graph cannot assume one block shape repeated `num_hidden_layers` times.
- Nemotron-H checkpoints are hybrid: most layers are Mamba-2 state-space layers, interleaved with a few attention layers, which needs a recurrent state (not a KV history) carried from step to step.

## Governing contract

The shared state, graph and Reference CPU work required for Nemotron-H Mamba-2
is tracked in [Magnetar #223](https://github.com/astorise/Magnetar/issues/223).
Its grouped and biased expert routing also depends on
[Magnetar #198](https://github.com/astorise/Magnetar/issues/198) and
[#216](https://github.com/astorise/Magnetar/issues/216). A real component will target the same
`model-component-graph-contract` WIT interface (`magnetar:model-component-graph`)
`components/qwen` and `components/llama` implement, extended additively
where this family needs Operators or state the contract does not model yet.
Family-specific requirements will be scoped in the main repository's
`openspec/` (the `qualify-additional-model-and-state-families` change tracks
qualifying new families).

## Relationship to magnetar-runtime

This Component will be loaded and validated by the Runtime's Component
Engine (Wasmtime-backed on native targets, browser-hosted on `wasm32`) and
never run with direct hardware, filesystem, or network access. It is
pinned into the main [Magnetar](https://github.com/astorise/Magnetar)
repository as a git submodule at `components/nemotron`.
