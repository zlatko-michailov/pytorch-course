# Setup on WSL and Linux

The lessons run on CPU. No NVIDIA driver, CUDA toolkit, Apple Silicon, GPU
passthrough, Jupyter server, or cloud account is required.

This guide covers **Ubuntu 24.04** and **openSUSE Tumbleweed** on x86_64, both
in WSL 2 and on native Linux. Tumbleweed uses distro packages; Ubuntu uses a
virtual environment and PyTorch wheels. Other glibc-based x86_64 distributions
can use the wheel profile with equivalent prerequisites and glibc 2.28 or
newer. The wheel profile does not cover Alpine/musl or ARM64.

Use **Python 3.12 or 3.13**. The commands below use 3.12 on Ubuntu and 3.13
on openSUSE Tumbleweed. Newer and older versions are outside the project's
declared range. Around 8 GB of RAM and a few GB of free disk space are a
comfortable starting point, not hard minimums. Keep the documented small image
subsets for CPU experiments; full-dataset ResNet training costs much more.

## 1. Windows only: prepare WSL 2

Skip this section on native Linux. Reuse an existing suitable WSL 2 distribution
if you have one; there is no need to install a second copy.

WSL's installation commands require Windows 11 or Windows 10 version 2004+
(build 19041+) with virtualization enabled.

In **Windows PowerShell as administrator**, choose one distribution to install.
To see the available names, run `wsl --list --online`.

For Ubuntu 24.04:

```powershell
wsl --install -d Ubuntu-24.04
```

For openSUSE Tumbleweed:

```powershell
wsl --install -d openSUSE-Tumbleweed
```

Restart Windows if requested, then launch your distribution and complete its
first-run setup. Check the distribution's WSL version from PowerShell:

```powershell
wsl --list --verbose
```

The `VERSION` column should say `2`. If your distribution is still on WSL 1,
convert it with `wsl --set-version openSUSE-Tumbleweed 2`, substituting its
actual name from the list if different. No GPU configuration is required.

All remaining commands, except the explicitly labeled offline PowerShell
example, run in the **Linux terminal**, not Windows PowerShell.

## 2. Install Linux prerequisites

### Ubuntu 24.04

```sh
sudo apt update
sudo apt install python3.12 python3.12-venv python3-pip ca-certificates libgomp1 libstdc++6
python3.12 --version
uname -m
```

Expect Python 3.12 and `x86_64`. For the wheel-based setup on other
distributions, install equivalent packages. Use a versioned Python 3.12 or
3.13 command rather than replacing the system interpreter.

### openSUSE Tumbleweed

On Tumbleweed, install Python 3.13 and CPU PyTorch from the standard
Tumbleweed repositories:

```sh
sudo zypper refresh
sudo zypper install --no-recommends python313 python313-torch
python3.13 --version
uname -m
```

Expect Python 3.13 and `x86_64`. Use `python3.13` directly: `zypper` manages
the Python dependencies, and neither `venv` nor `pip` is needed. Continue with
step 3, then skip step 4. Throughout the course, substitute `python3.13` for
`.venv/bin/python`.

## 3. Bring over the source, not the Mac environment

Clone the course with Git or copy the source folder. The examples below assume
it is at `~/src/pytorch-course`; use your existing checkout's location instead
if different.

In WSL, prefer the Linux filesystem (`~/src/...`) rather than running from
`/mnt/c/...`, a Windows OneDrive directory, or a Windows-created virtual
environment. This avoids filesystem overhead and environment/symlink problems.
The Windows copy can be the transfer source, but run the course from Linux.

Keep `README.md`, this guide, `CURRICULUM.md`, `pyproject.toml`, `requirements/`,
`course/`, `lessons/`, `scripts/`, `tests/`, and the workflow if using GitHub.
Do **not** transfer `.venv/`, `.python/`, `.bootstrap/`, `.cache/`,
`__pycache__/`, or `.DS_Store`. You do not need `artifacts/` or `.artifacts/`:
running lessons in order recreates their checkpoints. Transfer optional data
and weights separately when needed.

The Mac virtual environment and macOS ARM64 wheel bundle cannot run on Linux.
A Windows virtual environment and Windows wheels cannot run inside WSL either.
Use the interpreter from your Linux setup rather than trying to repair a
copied environment.

## 4. Ubuntu and other wheel-based setups: create a CPU-only environment

**Skip this step on openSUSE Tumbleweed.**

From the Linux course folder, with no copied `.venv` present:

```sh
cd ~/src/pytorch-course
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -r requirements/linux-cpu.txt
.venv/bin/python -m pip check
```

If using Python 3.13, replace `python3.12` with `python3.13` in the `venv`
command. To install from downloaded wheels instead, see
[Offline installation](#offline-installation). No lesson itself downloads
packages or data.

The [Linux CPU profile](requirements/linux-cpu.txt) pins `torch==2.8.0+cpu`.
That release meets the project's `torch>=2.8,<3` requirement, has official
Python 3.12/3.13 Linux wheels, and has a matching optional torchvision release.
The `+cpu` requirement prevents accidentally selecting a CUDA build, even when
an index contains both. This is a separate Linux setup profile, not a request
to downgrade the existing Mac environment. Transitive package versions can
still vary; these requirement files are not a complete hashed lockfile.

**Do not use the existing `uv.lock` as the Linux CPU installation profile.**
It records the original environment and includes CUDA dependencies for Linux.
Use the pip requirements above instead, and do not run `uv sync` over that
environment afterward.

Activation is optional. `.venv/bin/python` explicitly selects the right
interpreter on both Linux and macOS. Do not use `sudo pip`, Windows `python.exe`,
or Windows `py` to run lessons inside WSL.

## 5. Verify and start learning

Run these commands from the Linux course folder. On openSUSE Tumbleweed:

```sh
python3.13 -c "import sys, torch; print(sys.executable); print('torch:', torch.__version__); print('CUDA build:', torch.version.cuda); assert torch.version.cuda is None and torch.version.hip is None, 'Expected a CPU-only build'"
python3.13 lessons/01-learn-a-line/train.py
python3.13 -m lessons.02-inspect-gradients.train
```

On Ubuntu and other wheel-based setups:

```sh
.venv/bin/python -c "import sys, torch; print(sys.executable); print('torch:', torch.__version__); print('CUDA build:', torch.version.cuda); assert torch.version.cuda is None and torch.version.hip is None, 'Expected a CPU-only build'"
.venv/bin/python lessons/01-learn-a-line/train.py
.venv/bin/python -m lessons.02-inspect-gradients.train
```

Both setups should report `CUDA build: None`. The wheel setup reports
`2.8.0+cpu`; Tumbleweed reports the version installed by `zypper`. The first
lesson should learn approximately weight `2`, bias `1`, and predictions `[7, 9]`.

The base wheel setup may print a PyTorch warning about missing NumPy; the
torch-only lessons do not need it. Optional torchvision brings in its own
NumPy/Pillow dependencies when you reach real transfer learning.

Run the whole offline course with:

```sh
.venv/bin/python scripts/check_course.py
```

On Tumbleweed, run `python3.13 scripts/check_course.py` instead.

This runs lessons in order, including saved-model prerequisites. Image and
transfer lessons use explicitly synthetic `--smoke` paths in this command;
passing it does not establish real Fashion-MNIST or pretrained-model quality.
See [all focused check commands](README.md#course-checks) for additional contracts.
On a slow or resource-constrained machine, `--timeout 300` raises the checker's
per-lesson deadline without changing the training configuration.

The [Linux CPU workflow](.github/workflows/linux-cpu.yml) runs the same offline
course and contracts on Ubuntu 24.04 with Python 3.12 and 3.13 when this project
is hosted on GitHub with Actions enabled. It also checks that the optional
torchvision wheel imports with its matching CPU PyTorch build. It does not
download datasets or pretrained weights.

For VS Code on Windows, use Microsoft's WSL extension and open the folder
**in WSL** (for example, `code .` from the Linux course folder). Install the
Python extension in that WSL context. Select `/usr/bin/python3.13` on Tumbleweed
or `.venv/bin/python` for the wheel setup, not an interpreter installed on Windows.

## Optional real transfer learning

Sessions 18-25 read local Fashion-MNIST files directly and do not require
torchvision. All synthetic smoke paths also work with the base profile.

For the **real ResNet** path in Sessions 30-33, add torchvision for your setup.
On openSUSE Tumbleweed:

```sh
sudo zypper install --no-recommends python313-torchvision
python3.13 -c "import torch, torchvision; print('torch:', torch.__version__, 'torchvision:', torchvision.__version__)"
```

`zypper` selects the matching CPU packages and their dependencies.

On Ubuntu and other wheel-based setups, add the
[matching vision wheels](requirements/linux-vision-cpu.txt):

```sh
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -r requirements/linux-vision-cpu.txt
.venv/bin/python -m pip check
.venv/bin/python -c "import torch, torchvision; print('torch:', torch.__version__, 'torchvision:', torchvision.__version__)"
```

This pins `torchvision==0.23.0+cpu` alongside `torch==2.8.0+cpu`; pip resolves
its required NumPy/Pillow dependencies. Do not install an arbitrary latest
torchvision alongside a differently versioned PyTorch.

Supply the local dataset files described in
[Session 18](lessons/18-images-flat/README.md) and the trusted ResNet weights
and digest described in [Session 30](lessons/30-transfer-contract/README.md).
The package installation does not include these resources. The lesson commands
and CPU-sized subsets are the same on Linux and macOS; paths such as
`data/fashion` are relative to the course folder.

## Offline installation

This section is for the wheel-based setup, not openSUSE Tumbleweed's `zypper`
setup.

On a Linux x86_64 machine with internet access and the same Python minor version
as the destination, download a complete wheel set:

```sh
python3.12 -m pip download --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -r requirements/linux-vision-cpu.txt --dest wheelhouse-linux
```

Substitute `python3.13` if the destination uses Python 3.13. Using the vision
profile also includes the base profile and its dependencies.
Use `requirements/linux-cpu.txt` instead if only the base course is needed.

If the connected machine is **Windows**, it can download Linux wheels without
running them. With Python 3.12 installed and the updated course as the current
folder, run this in **PowerShell**; the long download command is one line:

```powershell
py -3.12 -m pip download --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 --python-version 3.12 --implementation cp --abi cp312 -r requirements/linux-vision-cpu.txt --dest wheelhouse-linux
if ($LASTEXITCODE -ne 0) { throw "Download failed; do not use an incomplete wheel set." }
(Resolve-Path .\wheelhouse-linux).Path
```

The final line prints the full download folder path. These commands target
Python 3.12 on Linux x86_64, **not** Windows or macOS. Use matching Python 3.12
on the download machine too so dependency markers are evaluated consistently.
For a Python 3.13 destination, use a Python 3.13 downloader and change the
target version and ABI to `3.13` and `cp313`. An ARM64 destination needs a
different, explicitly matched wheel profile; do not use these x86_64 files.

Transfer the complete `wheelhouse-linux` directory to the destination.
This generated package directory is ignored by Git; do not commit its wheels.
After installing the Linux OS prerequisites and creating `.venv`, install
without contacting any package index:

```sh
.venv/bin/python -m pip install --no-index --find-links /path/to/wheelhouse-linux -r requirements/linux-cpu.txt
.venv/bin/python -m pip check
```

Replace `/path/to/wheelhouse-linux` with the actual transferred directory.
For real transfer learning, use `requirements/linux-vision-cpu.txt` instead.
If pip reports a missing or incompatible wheel, the set does not match the
target or is incomplete; obtain the correct files rather than allowing a
network fallback or source build.

## References

- [Microsoft: install WSL](https://learn.microsoft.com/en-us/windows/wsl/install)
- [Microsoft: filesystems and WSL performance](https://learn.microsoft.com/en-us/windows/wsl/filesystems)
- [PyTorch: version-specific CPU installation commands](https://pytorch.org/get-started/previous-versions/)
- [Torchvision: version compatibility](https://github.com/pytorch/vision#installation)
