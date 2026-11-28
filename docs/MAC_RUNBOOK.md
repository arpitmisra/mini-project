# Mac runbook

**Start here: [MAC_DEMO_GUIDE.md](MAC_DEMO_GUIDE.md)** — the step-by-step walkthrough from a fresh Mac to the interactive dashboard (prerequisites, setup, getting the dataset, the demo, every dashboard control, troubleshooting).

Command order in short, inside the `mini-project` folder on an Apple Silicon Mac with Python 3.12:

```bash
bash oct.sh setup
bash oct.sh test
bash oct.sh demo "/path/to/OCT2017"
open outputs/demo/index.html
```

For dense feature extraction use `bash oct.sh run "/path/to/OCT2017"` then `bash oct.sh show`; add `--full` to both for the whole dataset. Detailed options are in [USAGE.md](USAGE.md).

The default is frozen pretrained DINOv2 on PyTorch CPU, not the earlier MLX adaptation experiment.
