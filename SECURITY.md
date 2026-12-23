# Security policy

Report vulnerabilities privately, not in a public issue. localsr-npu follows LocalSR's
[security policy](https://github.com/HerRei/local-upscale/blob/main/SECURITY.md), which gives
the address to write to. Include the localsr-npu version, your Mac model, the macOS version
and steps to reproduce.

Only the latest version receives security fixes.

Checkpoints are read with `torch.load(weights_only=True)` or from safetensors, so a model
file must not be able to run code. A checkpoint that does is a vulnerability; please report
it.
