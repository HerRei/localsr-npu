# Security policy

Report vulnerabilities privately, not in a public issue. localsr-npu follows LocalSR's
[security policy](https://github.com/HerRei/local-upscale/blob/main/SECURITY.md), which gives
the address to write to. Include the localsr-npu version, your OS, CPU/NPU/GPU model,
driver versions and steps to reproduce.

Only the latest version receives security fixes.

Checkpoints are read with `torch.load(weights_only=True)` or from safetensors, and video
inputs open with FFmpeg's `file` protocol whitelist only, so neither model files nor local
media paths should be able to execute code or open network URLs. Any file that bypasses
those boundaries is a vulnerability; please report it.
