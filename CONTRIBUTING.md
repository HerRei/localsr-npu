# Contributing

localsr-npu is the NPU and ONNX accelerator runtime of
[LocalSR](https://github.com/HerRei/local-upscale) packaged as a standalone library. Its
Core ML, OpenVINO and DirectML routes share LocalSR's gate and tiling contract so that
both produce matching pixels; changes to shared runtime rules belong in LocalSR first and
are ported here with matching tests.

## Setting up

You need Python 3.11 or later. On a Mac with Apple silicon:

```sh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/ruff check src tests bench
.venv/bin/ruff format --check src tests bench
```

On Linux x86_64 (with an optional Intel Core Ultra NPU):

```sh
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[openvino,image,video,test]" ruff
.venv/bin/python -m pytest
```

The tests build their own tiny networks and clips and download nothing. Hardware-specific
tests skip with a reason when Core ML, OpenVINO or VideoToolbox is unavailable. The
byte-for-byte comparison against the LocalSR app (`tests/test_matches_app.py`) runs when
LocalSR's source is on `PYTHONPATH`; its docstring shows the command.

## Making a change

Keep a change small enough to review. In the pull request, describe the problem, the
resulting behaviour and the checks you ran, naming the hardware, OS and driver versions
tested. Add a regression test for any reproducible bug. A CPU-only run does not verify a
Neural Engine, Intel NPU or DirectML change.

Do not commit checkpoints, compiled NPU/Core ML programs, media or virtual environments.

## Contributor licence agreement

localsr-npu is written and maintained by Hermes Reisner, who holds its copyright. It is
under the GNU AGPL v3 (only) with the section 7 terms in `LICENSE-EXCEPTIONS`. Contributions
are accepted under the same agreement as LocalSR's, the
[LocalSR contributor licence agreement](https://github.com/HerRei/local-upscale/blob/main/docs/legal/CLA.md),
read with "localsr-npu" in place of "LocalSR". Under that agreement, for each contribution
you:

1. grant Hermes Reisner, and whoever takes over the project from him, a perpetual,
   worldwide, non-exclusive, royalty-free and irrevocable licence to use, copy, change,
   publish, distribute and sublicense it, and to relicense it under any terms, open source
   or not;
2. grant them a licence of the same kind under any patent you can license that your
   contribution infringes;
3. let everyone else receive it under the GNU AGPL v3 with the terms in `LICENSE-EXCEPTIONS`;
4. keep your copyright: this is a licence, not a transfer;
5. confirm that the contribution is your own work or that you have the right to send it
   under these terms, and name any third-party code or material in it with its licence;
6. give it as it is, without warranty, except where the law requires one.

The linked agreement is the binding text. To agree, write "I agree to the LocalSR
contributor licence agreement" in your pull request or in the issue comment that sends your
contribution. Once is enough.
