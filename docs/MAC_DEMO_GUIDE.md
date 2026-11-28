# See the OCT patch dashboard on a Mac — step by step

This guide takes a Mac from nothing to the interactive dashboard. Every command is typed in **Terminal** (press Cmd+Space, type `Terminal`, press Return). Copy each grey block exactly, one block at a time, and wait for it to finish before the next.

| Path | What you see | Needs the OCT dataset? | Time |
|---|---|---|---|
| A. Quick check | Dashboard on a random-noise image (proves everything works) | No | about 10 minutes, mostly installing |
| B. One real scan | Dashboard on any OCT image you have | One image file | 1 minute after A |
| C. Full demo | Index page with one guided dashboard per class (CNV, DME, DRUSEN, NORMAL) plus a noise control | Yes, unpacked locally | 1 minute after A, plus the download |

Nothing here trains a model, and no command downloads the OCT dataset for you. The dashboard runs entirely in your browser from saved files; it needs no server and no internet once generated.

---

## Step 1 — Check Python and Git

```bash
python3 --version
git --version
```

- **Python** must be **3.10 to 3.14**; **3.12 is recommended**. If the command is missing or the version is outside that range, install Python 3.12 from [python.org/downloads/macos](https://www.python.org/downloads/macos/) (or `brew install python@3.12` if you use Homebrew), then open a new Terminal window.
- **Git**: if macOS offers to install the "command line developer tools", click **Install**, wait, then run `git --version` again.

Use an **Apple Silicon Mac (M1 or newer)**. The pinned PyTorch 2.9.1 publishes no builds for Intel Macs, so setup cannot install there. The full workflow is tested in CI on macOS 15 (Apple Silicon); the optional MLX fine-tuning experiments also need macOS 15 or newer. Note that the `python3` that comes with Apple's developer tools is often 3.9, which is too old: install 3.12 as above.

## Step 2 — Download the code

```bash
cd ~/Desktop
git clone https://github.com/arpitmisra/mini-project.git
cd mini-project
```

Already downloaded earlier? Update it instead:

```bash
cd ~/Desktop/mini-project
git pull --ff-only
```

All later commands are run **inside the `mini-project` folder**. If you open a new Terminal window, run `cd ~/Desktop/mini-project` first.

## Step 3 — Install (once)

```bash
bash oct.sh setup
```

This creates a private Python environment in `mini-project/.venv-dense` and installs PyTorch and the other pinned packages. It takes a few minutes and needs internet. It changes nothing outside the folder. It ends with:

```
Setup complete. Next: bash oct.sh test
```

If your default `python3` is not 3.12, point setup at it explicitly, for example `PYTHON=python3.12 bash oct.sh setup`.

## Step 4 — Self-test (once)

```bash
bash oct.sh test
```

The first run downloads the pretrained DINOv2 model (about 89 MB) and checks it on two artificial images. Wait for **PASS**. It does not touch any OCT data.

---

## Path A — Dashboard on random noise (no data needed)

```bash
bash oct.sh inspect --output-dir outputs/noise-check
open outputs/noise-check/dashboard.html
```

The dashboard opens in your default browser (Safari, Chrome and Firefox all work). Press **Next →** to walk through the tour. Structured-looking maps on noise are expected; this path only proves the software works.

## Path B — Dashboard on one real OCT scan

Replace the path with any OCT image (`.jpeg`, `.jpg` or `.png`). Tip: type `bash oct.sh inspect ` (with a space), then drag the image file from Finder into Terminal to paste its path.

```bash
bash oct.sh inspect "/path/to/scan.jpeg" --output-dir outputs/my-scan
open outputs/my-scan/dashboard.html
```

Use a new `--output-dir` for each new image.

## Path C — Full demo: one guided dashboard per class

### C1. Get the Kermany OCT dataset (once)

Download it from either source and unpack it anywhere, for example in Downloads:

- [Mendeley Data — Kermany et al., "Large Dataset of Labeled OCT and Chest X-Ray Images"](https://data.mendeley.com/datasets/rscbjbr9sj/2) (use the OCT archive), or
- [Kaggle — paultimothymooney/kermany2018](https://www.kaggle.com/datasets/paultimothymooney/kermany2018), a repackaged copy that also has a `val` folder (needs a free Kaggle account).

The download is several gigabytes. The demo reads only one image per class from the `test` folder.

Check the folder: list it and look for a `test` folder that contains the four class folders.

```bash
ls "$HOME/Downloads/OCT2017"
ls "$HOME/Downloads/OCT2017/test"
```

You should see `train  test` (and possibly `val`), then `CNV  DME  DRUSEN  NORMAL`. If your folder has a different name or location, use that path in the next command instead. Passing a parent folder also works: the demo searches up to four levels down for `test/CNV`, `test/DME` and so on.

### C2. Build and open the demo

```bash
bash oct.sh demo "$HOME/Downloads/OCT2017"
open outputs/demo/index.html
```

The first line prints the folder it used, then `[1/5] CNV …` to `[5/5] NOISE …` and ends with `Demo ready.` It takes about 30 seconds on a laptop CPU; running it again reuses the saved results instantly.

If it says **"No 'test' folder with CNV/DME/DRUSEN/NORMAL subfolders found"**, the path is wrong: it still builds the noise control so you can see the page, but check the path with `ls` as in C1.

The index page shows a thumbnail for each scan and a chart comparing them. **Click a scan** to open its guided dashboard; **← All demo scans** returns to the index.

---

## Using the dashboard

Use the browser full screen (Ctrl+Cmd+F) and zoom with Cmd + / Cmd − so the scan and the right-hand panel fit together.

| Part | What it does |
|---|---|
| **Next → / ← Back** and the numbered circles | The 8-step guided tour. The right arrow key, Page Down or a presentation clicker also advance it. **Show speaker notes** adds a one-line talking point per step. |
| **Show** | Chooses what is drawn on the scan: *Scan only*, *Where a patch looks* (attention), *Look-alike patches* (cosine similarity), *Pearson*, *Where CLS looks* (the summary token), *Pull toward CLS* (the EDIT-paper attention sink). |
| **Attention head** | One of the 6 heads or their average (attention views only). |
| **Block (layer)** | Block 1–12 for the two CLS views. Patch-to-patch attention is saved for block 12. |
| **Input scaling** | Pretrained ImageNet mean/std vs plain RGB/255, on the same scan and weights. |
| **Overlay / Patch grid** | Heatmap strength, and the 16 × 16 grid of 14-pixel patches. |
| **The scan** | Click a patch to select it (yellow box). Hover to see its value. After clicking, arrow keys move the selection. |
| **Right-hand panels** | The current view explained in plain words with exact numbers, and the five strongest patches (click one to highlight it). |
| **Attention-sink chart** (scroll down) | Share of each patch's attention sent to CLS in all 12 blocks, per head and on average, as a multiple of an even share (1/257). Click a block to show it on the scan. |
| **Input-scaling table and sanity checks** (scroll down) | Side-by-side numbers for the two input scalings, and checks that the saved arrays are valid and reproducible. |
| **Dark / light** (top right) | Switches the colour theme. |

The maps show how the frozen network routes and compares information. They are **not lesion masks** and were not trained with disease labels. The class name at the top comes from the dataset folder; the model never sees it.

## Where the files are

| You ran | Open |
|---|---|
| Path A | `outputs/noise-check/dashboard.html` |
| Path B | `outputs/my-scan/dashboard.html` |
| Path C | `outputs/demo/index.html` (dashboards in `outputs/demo/cnv-1/`, `dme-1/`, `drusen-1/`, `normal-1/`, `noise-control/`) |

Each folder also holds `arrays.npz` (every number on the page, float32) and `report.json` (model version, image checksum and settings). To reopen a dashboard later, double-click its `dashboard.html` in Finder; nothing has to be re-run.

## If something goes wrong

| Message or symptom | What to do |
|---|---|
| `python3: command not found` | Install Python 3.12 (Step 1), then open a new Terminal window. |
| `Use Python 3.10-3.14 (3.12 recommended)` | Install 3.12 and run `PYTHON=python3.12 bash oct.sh setup`. |
| `Run setup for pretrained inspection…` | Setup has not been run in this folder: run `bash oct.sh setup`. Check you are inside `mini-project`. |
| `No such file or directory: oct.sh` | You are in the wrong folder: `cd ~/Desktop/mini-project`. |
| Setup or test fails while downloading | Check the internet connection and run the same command again; finished parts are reused. |
| Demo shows only the noise control | The dataset path is wrong: see C1. |
| `open` starts the wrong app | Drag `dashboard.html` from Finder onto a browser window. |
| Any other `ERROR:` | Send the command you ran plus `outputs/research-error.log` (for `inspect` and `demo`) or `outputs/last-error.log` (for `test`, `run` and `show`). For a failing `setup`, copy the last lines Terminal printed. |

## Optional extras

- **Talk track** for presenting the demo: [DEMO_SCRIPT.md](DEMO_SCRIPT.md).
- **Attention-sink audit over 200 scans** (about 75 seconds on CPU): `.venv-dense/bin/python scripts/sink_audit.py "$HOME/Downloads/OCT2017" --per-class 50`, results in `outputs/sink-audit/summary.json`.
- **Dense features for 12 scans**: `bash oct.sh run "$HOME/Downloads/OCT2017"` then `bash oct.sh show`.
- **Native MLX backend and LoRA / full fine-tuning checks** (macOS 15+): see section 5 of the [README](../README.md) and the [research runbook](RESEARCH_WORKFLOW.md).
