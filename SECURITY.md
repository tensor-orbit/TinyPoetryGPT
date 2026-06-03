# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in Tiny PoetryGPT, please **do not**
open a public issue. Instead, privately report it via the **Security** tab in
the GitHub repository (Security → Report a vulnerability).

Please include:

- A description of the vulnerability
- Steps to reproduce
- Affected versions (commit hash or release tag)
- Any potential mitigations you've identified

You will receive a response within 48 hours. We will keep you updated on the
progress toward a fix and public disclosure.

## Scope

This project is an educational language model training pipeline. Security
considerations include:

- **Model files (`*.pt`, `*.bin`):** PyTorch checkpoint files can contain
  arbitrary Python objects. Only load checkpoints from trusted sources.
- **Data processing scripts:** Scripts under `src/scripts/` read and write
  files from local paths. Review data sources before running them.
- **Training artifacts:** Pretrained checkpoints and generated text may
  inadvertently memorize training data.

## Supported Versions

Only the `main` branch is actively maintained. We recommend using the latest
commit for security-sensitive deployments.

| Version | Supported          |
| ------- | ------------------ |
| main    | :white_check_mark: |
| < 1.0   | :x:                |
