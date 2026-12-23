# Contributing

localsr-npu is the Neural Engine part of [LocalSR](https://github.com/HerRei/local-upscale)
as a library. Its Core ML route is LocalSR's code, copied so that both produce the same
pixels, so a change to that route belongs in LocalSR first and is copied here after.

## Setting up

You need Python 3.11 or later. On a Mac with Apple silicon:

```sh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/ruff check src tests bench
.venv/bin/ruff format --check src tests bench
```

The tests make their own tiny networks and clips; they download nothing. Off macOS, or
without the `coreml` extra, the Core ML tests are skipped with the reason. The comparison
with the LocalSR app (`tests/test_matches_app.py`) runs only when the app's source is
importable; its docstring has the command.

## Making a change

Keep a change small enough to review. In the pull request, describe the problem, the
resulting behaviour and the checks you ran, and say which Mac and macOS version you used.
Add a regression test for a reproducible bug. A CPU run says nothing about the Neural
Engine.

Do not commit checkpoints, converted Core ML programs, media or virtual environments.

## Contributor licence agreement

localsr-npu is written and maintained by Hermes Reisner, who holds its copyright. It is
under the GNU AGPL v3 (only) with the section 7 terms in `LICENSE-EXCEPTIONS`. Contributions
are accepted under the same agreement as LocalSR's, the
[LocalSR contributor licence agreement](https://github.com/HerRei/local-upscale/blob/main/docs/legal/CLA.md),
read with "localsr-npu" in place of "LocalSR". In short, for each contribution you:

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
