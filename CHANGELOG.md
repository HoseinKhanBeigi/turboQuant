# Changelog

All notable user-visible changes to this project will be documented in this file.

## Unreleased

### Added

- Runtime-dispatched SIMD backend selection for hot CPU kernels.
- Optional experimental Burn/WGPU batch backend for MSE workflows and hybrid `TurboQuantProd` scoring.
- End-to-end benchmark CLI for synthetic and real-model KV traces.
- Safetensors trace loader and Hugging Face exporter for pre-RoPE Q/K/V data.
- Repository contract docs: `AGENTS.md`, `ARCHITECTURE.md`, and `CONTRIBUTING.md`.
- Tract-based end-to-end ONNX decoder runner with tokenizer loading, prefill, iterative decoding, and explicit `past_key_values` reuse.
- Real-model benchmark mode with exact, quantized, and side-by-side comparison flows.
- ONNX export helper for lightweight decoder-only Hugging Face models plus pinned Python requirements for the export path.
- CI-safe tiny ONNX fixture test for the real-model/runtime plumbing and an ignored manual smoke test for exported bundles.

### Changed

- CI now runs clippy, tests, docs, and example checks with `--all-features`.
- README now includes an explicit project status statement, limitations register, roadmap, and contribution/help links.
- The benchmark CLI now labels workloads explicitly as `synthetic`, `trace`, or `real-model`.
- Real-model evaluation is documented around supported lightweight presets (`SmolLM2-135M-Instruct` and `Qwen2.5-0.5B-Instruct`) and the tract CPU backend.
- Rust dependencies were upgraded to current stable releases, including `burn` 0.20.1, `tract-onnx` 0.22.1, `tokenizers` 0.22.2, `clap` 4.6.0, and `criterion` 0.8.2.

### Fixed

- Batch scoring and dequantization now validate serialized batch layouts before decoding, preventing malformed payloads from causing panics or silent wrong behavior.
- Trace loading now rejects negative and out-of-range query positions instead of coercing them into a different prefix.
- WGPU scoring paths now validate batch dimensions and bit widths with the same contract as CPU paths.
- Quantized KV caches can now reconstruct keys as well as values, which the real-model path needs for approximate past-key replay.
