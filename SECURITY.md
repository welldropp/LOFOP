# Security Policy

## Supported versions

Security fixes are applied to the latest `1.x` release and the development
branch.

| Version                | Supported |
|------------------------|-----------|
| latest `1.x` release   | Yes       |
| older releases         | No        |

## Reporting a vulnerability

Please report security issues privately rather than opening a public issue.

- Preferred: open a private advisory via GitHub Security Advisories
  ("Report a vulnerability" on the repository's Security tab).
- Alternatively, email the maintainer at `durgamani.d.e.c.e.50@gmail.com` with
  a description, affected version, and reproduction steps.

We aim to acknowledge reports within a few days and to provide a remediation
timeline after triage. Please give us a reasonable window to release a fix
before any public disclosure.

## What LOFOP protects you from

These files can come from a stranger. LOFOP checks them, and a test covers each rule:

- **Checkpoints** (`.pt`, `.pth`) load with `weights_only=True`, so a file cannot run code.
  This promise depends on PyTorch: see *Minimum versions*.
- **ONNX models.** The C++ SDK and `lofop.runtime` check the type, shape and size of every
  output they read, and refuse a file that does not fit.
- **Dataset archives and annotation files.** Nothing is written outside the dataset directory,
  links in archives are skipped, images are fetched over `http(s)` only, and a converted dataset
  gets copies of pictures only. COCO and VOC archives must match a pinned checksum.
- **Pictures.** Only common photo formats are opened, whatever the file is called.
- **Weights from the hub** must match the SHA-256 checksum that LOFOP or the hub publishes.
- **Your Hugging Face token** goes to the configured hub only, and never over plain `http` to
  another machine.
- **Camera and stream addresses.** The login, the query and `name=value` parts of the path stay out
  of LOFOP's file names and error messages. An address where LOFOP cannot tell what is secret is
  shown as `***`. Two things stay visible: a secret that is itself a part of the path
  (`https://host/SECRET/live.m3u8`), and whole addresses in warnings that OpenCV and FFmpeg print
  themselves.

## What you must still trust

- **Config files (YAML) and plugins.** A config can build any registered component, and a plugin
  is ordinary Python code. Treat both like a program.
- **`resume=` with an RF-DETR model.** The rfdetr trainer reads its own resume file in full,
  which can run code. Resume only from files your own training wrote.
- **Objects365 archives** have no published checksum; they are fetched over `https` without one.
- **Video files and streams** are decoded by OpenCV and FFmpeg. Keep `opencv-python-headless`
  up to date if you open videos from strangers.

The native C++ ops are compiled from the source files in the package, and only when you call
`build_native()`.

## Minimum versions

Some minimum versions in `pyproject.toml` are security fixes. Do not lower them:

| Package | Minimum | Why |
|---|---|---|
| torch | 2.10 | before 2.6 (CVE-2025-32434) and 2.10 (CVE-2026-24747), a checkpoint could run code or corrupt memory even with `weights_only=True` |
| rfdetr | 1.13 | versions before 1.9 load a checkpoint in a way that runs its code; 1.13 is the oldest one LOFOP is tested with |
| transformers | 5.10 | a model's config could run code before 5.3 (CVE-2026-4372) and write files outside its folder before 5.10 (CVE-2026-9856) |
| pillow | 13.0 (12.3 on Python 3.10) | memory errors when opening or saving pictures |
| onnx | 1.22 | known vulnerabilities in reading models |
| opencv-python-headless | 4.8.1.78 | the bundled libwebp could be made to run code by a picture (CVE-2023-4863) |

**There is no safe version for Intel Macs.** PyTorch 2.10 has no packages for them, so
`pip install lofop` gives them LOFOP 1.3.3 without an error. `lofop version` shows what you have.

**Use Python 3.11 or newer for pictures from strangers.** Python 3.10 no longer gets security
fixes, and neither does Pillow for it: 12.3, its last release there, has about forty known
vulnerabilities that only 13.0 fixes.
