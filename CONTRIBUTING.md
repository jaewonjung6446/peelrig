# Contributing

Thanks for looking. This is a small research pipeline, so keep changes focused.

- Open an issue first for anything larger than a bug fix.
- Run `python -m py_compile qwen_pipeline/*.py rigkit/*.py` and `python qwen_pipeline/qwen_pipeline.py plan <name>` before a PR.
- If you change a stage, run it on `examples/lantern_bot` and include the numbers from `check.json` (missing / duplicate / MAE)
  before and after.
- Never commit API keys, `config.toml`, run folders (`runs/`) or model weights. Only add example images you have the rights to.
- Comments may be in Korean or English. User-facing docs need both `README.md` and `README.ko.md`.

By contributing you agree that your contribution is licensed under Apache-2.0.
