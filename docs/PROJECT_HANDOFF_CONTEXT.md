# OCT–DINOv2 research project: LLM handoff context

**Prepared 27 November 2026 for Arpit and a future assistant/LLM.** Treat this as project context, not as authority to publish, push, launch a full dataset run, contact the professor, or change the research question. Recheck the live repository before acting; this document describes the local state inspected on the preparation date. The working checkout is `C:\Users\Arpit\Desktop\OCT_DINO_PROJECT`, branch `main`, locally tracking `origin/main` at `93c5f09` when inspected. Repository: <https://github.com/arpitmisra/mini-project>.

## 1. The research question and the user's intent

The professor's central research question, as relayed by Arpit, is:

> How can we perform weakly supervised semantic segmentation of OCT scans to precisely segment diseased areas without precise segmentation ground truth, when the training set has only a disease label per image?

The motivating local dataset is the Kermany retinal OCT dataset, with image-level classes `CNV`, `DME`, `DRUSEN`, and `NORMAL`. Check the actual on-disk repackaging, patient IDs, split membership, and label semantics before asserting patient independence or using the dataset for a new claim. The original dataset description is at <https://data.mendeley.com/datasets/rscbjbr9sj/2>.

Important project milestones and their scope:

1. The early project attempted binary OCT classification and CAM-like localization. That is not the current pipeline; older root scripts are preserved historical prototypes.
2. The user then narrowed the immediate deliverable to DINO dense representations only, without a trained linear binary classifier. That decision remains true of the current feature-extraction deliverable.
3. The user subsequently agreed to optional self-supervised teacher–student adaptation, benchmarking pretrained DINOv2 against LoRA and full-backbone adaptation, followed by dense feature extraction. Disease labels are not used as the adaptation loss target.
4. The broader research objective remains image-label-supervised weak segmentation. The repository currently does **not** implement or validate the complete disease-label-to-lesion-mask method. It implements representations, inspection, an optional self-supervised adaptation experiment, and a diagnostic browser dashboard.

Do not collapse these into one claim. Pretrained feature extraction is the baseline. Self-supervised adaptation is a representation experiment. Image-level disease labels are metadata and possible future supervision for MIL/localization. Pixel masks, a target lesion ontology, and a validated segmentation head are not supplied by the current pipeline.

The eventual research hypothesis is that DINO patch representations, patch-to-patch relationships, perhaps class-conditioned evidence and anatomical constraints could support localization and extent recovery from image labels. This is a research direction, not an established result. A positive image diagnosis does not uniquely identify a complete pixel mask: a model can classify from one discriminative patch, a correlated anatomical pattern, or an acquisition shortcut.

## 2. User expectations and practical context

- Arpit wants explanations from first principles, with concrete examples, exact tensor shapes, intuitive mathematics and plain-language interpretation. Prior concise explanations felt too shallow.
- Professor-facing instructions should be exceptionally easy to follow, with a small number of exact commands and clear result locations.
- The professor works on a Mac. The user also specifically asked to try running MLX on the user's Windows CPU first. Current project evidence supports an explicit MLX CPU path on Windows and Apple Silicon CI. The default frozen pretrained path is PyTorch; optional native MLX experiments are separate.
- The user prioritizes local dataset mode. Never redownload an available local Kermany dataset. A configurable local path is supported, with optional KaggleHub fallback on full runs when local data cannot be resolved. Smoke tests are bounded and should not process or fetch the full dataset.
- Preserve the original disease class labels in metadata. Do not silently convert the task back into a binary classifier.
- Distinguish a figure/map/attention score from a validated clinical lesion mask. Avoid claiming clinical utility, precise boundaries, reproducible improvement, patient independence, full-data throughput, or complete paper reproduction without direct evidence.
- When discussing work, identify what is implemented, what was actually run and where, what evidence exists, what is untested, and what remains a hypothesis.
- The user asked to remove a professor's name and an old prototypes explanation paragraph from the public README in a previous request; retain that preference.

## 3. Current repository state and commands

The public repository is intended to be a compact OCT-DINOv2 research codebase. The default command wrapper is `oct.sh`; `oct.py` is a Python entry point for the default frozen baseline. The historical package name `oct_dinov2_mlx` remains even though the default path uses PyTorch and the optional path uses MLX.

### Professor's Mac baseline commands

```bash
git clone https://github.com/arpitmisra/mini-project.git
cd mini-project
bash oct.sh setup
bash oct.sh test
bash oct.sh inspect --output-dir outputs/noise-check
open outputs/noise-check/dashboard.html
```

The self-test downloads the pinned pretrained checkpoint (about 89 MB) if it is not cached; it does not download the OCT dataset. The inspection with no image uses deterministic synthetic random noise. It is a software sanity check, not evidence of disease recognition.

Inspect one real scan:

```bash
bash oct.sh inspect "/path/to/scan.jpeg" --output-dir outputs/my-scan
open outputs/my-scan/dashboard.html
```

Extract a bounded smoke sample from a local dataset:

```bash
bash oct.sh run "$HOME/Downloads/OCT2017"
bash oct.sh show
```

The README says smoke selection processes at most 12 scans (one per class per split, four classes × three splits); it does not full-scan image data. It creates dense frozen pretrained features. The local directory should have `train`, `val`, `test` and the four class folders. Smoke defaults prohibit dataset download.

Optional MLX CPU fine-tuning smoke checks use the self-supervised teacher–student procedure, then export dense features:

```bash
bash oct.sh setup-mlx
bash oct.sh finetune "$HOME/Downloads/OCT2017" --mode lora
bash oct.sh finetune "$HOME/Downloads/OCT2017" --mode full
bash oct.sh show --output-dir outputs/lora-imagenet-smoke
```

Each smoke adaptation runs one optimizer step, then extracts at most 12 scans; these commands are plumbing checks, not efficacy experiments. `--normalization unit` disables ImageNet mean/std while retaining RGB/255 scaling. Actual full runs require `--full`; those may invoke KaggleHub fallback unless offline. Read `README.md`, `docs/USAGE.md`, `docs/MLX_CPU.md`, `docs/RESEARCH_WORKFLOW.md` before proposing exact full-run commands.

Windows has the corresponding Python entry point, documented in the README/runbooks. Do not tell a Mac user that MLX training requires Apple GPU: the verified MLX CPU path is supported in current versions. Do not conflate it with the PyTorch baseline CPU path.

### Development history at a glance

The current local Git history shows the following milestones (the hash abbreviations are useful navigation anchors, not a guarantee these commits remain the remote tip later):

| Commit | Milestone |
|---|---|
| `30b29a6` | Reviewed local-first OCT DINOv2 MLX research pipeline. |
| `11c2dba` | Dense OCT features become the default deliverable; remove the active binary classifier stage. |
| `9e6f0eb` | Ordered Mac setup/execution instructions. |
| `b0773f5` | Add optional self-supervised DINOv2 adaptation before dense-only extraction. |
| `8e66148` | Simplify run/show commands and professor-facing documentation. |
| `f591e7d` | Real-tested pretrained PyTorch baseline and simplified Mac quick start. |
| `398a89c` | Add/verify native Windows MLX CPU DINOv2 execution. |
| `25fad4e` | Add patch attention browser dashboard and controlled MLX LoRA experiments. |
| `9c1c84b` | Simplify professor command wrapper and route environment selection. |
| `96bec10` | Fix differentiable MLX positional resize and restore Mac CI; detailed Mac/Windows evidence is in validation docs. |
| `93c5f09` | Document the passing Mac and Windows research workflows; locally observed `origin/main` tip at handoff preparation. |

The user previously explicitly requested publishing the project to GitHub, and that code workflow was carried out in earlier turns. The current discussion creates new research/context documentation and chat visuals; these new materials are not automatically pushed. Check live Git status and ask for an explicit push/publish instruction if none is present for the current turn.

### Output locations

| Operation | Outputs |
|---|---|
| `inspect --output-dir outputs/my-scan` | `dashboard.html`, `arrays.npz`, `report.json` |
| Default `run` + `show` smoke | `outputs/pretrained-smoke/dense_sample.npz`, `dense_sample.json`, `features_manifest.json` |
| Full local feature cache | `outputs/features/` (sharded arrays/metadata) |
| MLX adaptation | selected `outputs/<run>/finetuning/` checkpoint/history; extracted feature shards in that run's output/cache location |
| Per-image dashboard | standalone HTML with crop and inspected arrays embedded; can open offline after generated |

`outputs/`, datasets, environments, checkpoints and caches are gitignored. They do not get published just by committing source. A feature row uses CLS `(384,)`, patch matrix `(256,384)`, spatial grid `(16,16,384)` for 224×224 DINOv2 ViT-S/14. It corresponds to the transformed 224×224 center crop, not necessarily the entire original scan. Provenance and crop coordinates are saved by extraction/export code.

## 4. What the browser dashboard is and how to interpret it

There are **two different things called dashboards/visuals** in this project history:

1. The repository's browser-based OCT patch dashboard is implemented in `src/oct_dinov2_mlx/dashboard.py`, generated by `inspect` and saved as `outputs/<inspection>/dashboard.html`. This is the ongoing data-inspection tool the user and professor can open and interact with.
2. The EDIT-paper explainer visuals created in the prior conversation are separate inline educational widgets in the Codex visualization directory, outside the repository. They are not committed to GitHub and are not OCT results.

The repository dashboard is self-contained/offline after generation. It embeds the selected preprocessed scan crop and numerical arrays in HTML. The browser does not make a live model request. The inspection command runs the model first and saves its output; the dashboard then visualizes those saved arrays.

Its main controls are:

| Dashboard control/view | Meaning | Correct interpretation |
|---|---|---|
| Input preprocessing | `Pretrained mean/std` vs `RGB / 255 only` (`imagenet` vs `unit`) | Same scan crop and weights, two input distributions; unit still scales by 255. It is a normalization ablation, not another dataset. Per-view color normalization can obscure magnitude comparisons; read exact values/report. |
| Relationship | `Attention weights`, `Feature cosine similarity`, `Feature Pearson correlation` | These are distinct tensors/statistics. Attention is directed routing, cosine/Pearson are symmetric descriptor comparisons. None is a lesion probability. |
| Attention head | Mean of six heads or select head 0–5 | Available for attention only. Mean can hide different head behavior; compare per-head values carefully. |
| Query patch 0–255 | Select the patch whose row/map is examined | Index is row-major, left-to-right then top-to-bottom. Index `16*r+c` corresponds to grid row r, column c. Coordinates refer to the center crop. |
| Preprocessed crop | 224×224 input image after resize/crop/normalization visualization | Click a location to choose the query patch; reported coordinate belongs to this crop. |
| Query → all patches | Spatial 16×16 display of relationship between selected query and each patch | For attention, it shows a query's attention to patch keys; CLS mass is separately reported and omitted patch mass should not be silently treated as if rows sum to one after removing CLS. For cosine/Pearson, it shows feature similarity from selected patch. |
| All patch pairs | 256×256 matrix, rows=query patches and columns=key patches | Click a cell to inspect that query/key relationship. Attention may be asymmetric; cosine/Pearson should be symmetric up to numerical tolerance. |
| Selected pair readout | Query index → selected key index and numeric value | Use this for exact interpretation instead of relying only on color. |
| Meaning/report disclosure | Definition text and preprocessing/input/feature/attention sanity metrics | Machine checks show valid arrays and implementation behavior; they do not validate a medical hypothesis. |

When `Relationship=Attention`, the stored values are `softmax(Q K^T / sqrt(64))` for the selected layer/head **before** multiplication by V. This is only the routing tensor. The transformed representation is the subsequent weighted value combination and later network operations.

For query patch i, attention to a patch key j is `A[i,j]`; the CLS key is index zero. The most relevant slice for the paper's sink hypothesis is `A[patch queries, CLS key]`, not just the CLS query's outgoing row. In NumPy notation for attention stored as `[6,257,257]`:

```python
A[:, 0, 1:]   # CLS query -> patch keys
A[:, 1:, 0]   # patch queries -> CLS key
A[:, 1:, 1:]  # patch query -> patch key
```

Each full attention query row over 257 keys sums to one. The displayed 256-key patch submatrix row sums can be less than one because CLS was omitted. Renormalizing patch columns answers the conditional question “given that the destination is a patch, how is patch mass divided?” It does not reconstruct the original computation or prove CLS harms features.

For cosine, compare the angle between two final patch descriptor vectors. Pearson first subtracts each descriptor's mean across its 384 feature channels, then correlates those centered vectors. Cosine/Pearson symmetry is an implementation sanity check. Similar vectors can describe similar texture or anatomy without sharing lesion labels; high similarity is not semantic proof.

How to draw cautious conclusions:

1. Check image and crop first; ensure the target region was not cropped out.
2. Choose a relation and normalization; do not compare different relation scales as if they mean the same thing.
3. Select a query with a meaningful location; verify its row/column index.
4. Inspect multiple heads and layers, and keep color scale consistent where possible.
5. Check full numeric values, row sums, CLS mass, and whether matrix is symmetric only for symmetric metrics.
6. Compare normal and disease scans and repeated cases; a single example illustrates a behavior but cannot establish it.
7. To claim segmentation, compare predicted regions to independent expert masks or a defined evaluation protocol. An attention/similarity dashboard alone cannot establish lesion extent.

The dashboard's smoke mode deliberately also accepts deterministic random noise. Structured-looking texture in a noise output is expected from learned projections and is not evidence of model understanding.

Documented local Opera browser checks changed query and maps after clicks, changed relationship display after Pearson selection, disabled the attention-head control for non-attention relations, and changed matrices after normalization selection. Validation evidence is in `docs/RESEARCH_VALIDATION.md` (latest detailed record) and earlier `docs/VALIDATION.md`. This is software interaction evidence, not OCT segmentation accuracy.

## 5. The EDIT paper and what was learned from it

The paper deeply analyzed in the preceding turn is:

- Feng et al., **EDIT: Enhancing Vision Transformers by Mitigating Attention Sink through an Encoder-Decoder Architecture**, arXiv:2504.06738v2, revised 2025-10-16: <https://arxiv.org/pdf/2504.06738v2>.

The 16-page v2 was reviewed section-by-section, with all five equations, five figures and five tables transcribed/interpreted. There is no separate appendix in that PDF. The paper PDF itself is cached only in ignored `outputs/paper-edit/edit-v2.pdf` on this local workstation; it is not in Git. Adapted explanations are in `docs/EDIT_PAPER_STUDY_GUIDE.md` (currently an untracked local file as of this snapshot). The paper states/repository metadata links CC BY 4.0; attribute authors, link license and indicate adaptation if redistributing derived content.

### Mechanism

Ordinary ViT puts patches and CLS in one self-attention sequence. The authors claim patches can over-attend to CLS, diverting patch attention. EDIT removes CLS from the patch encoder. Its encoder uses standard multi-head patch self-attention and FFN residual blocks. At each depth, a separate CLS decoder uses one-head cross-attention to read that corresponding encoder-layer output and its own previous CLS state. Decoder weights are shared across depth. Final CLS goes to an image classifier. The attention equations still use softmax(QKᵀ/√d)V; cross-attention differs in query and key/value sources.

The paper analyzes ImageNet-pretrained DeiT3 Small/Base attention and reports a CLS incoming statistic over 10× the average other input-token value. The figure's precise aggregation is insufficiently specified; values above one are not single normalized probabilities, so do not claim that “90% of all attention goes to CLS.” A row-softmax toy example and formula are provided in the local study companion.

EDIT reports improved ImageNet top-1 classification, several transfer results and ADE20K supervised semantic segmentation with a Segmenter Mask Transformer. This supports a representation hypothesis in their settings. It does not establish OCT transfer, weakly supervised training, or complete lesion boundaries from disease labels.

### Numerical/results caveats captured in study guide

- Table 3's ImageNet-1k gains over paired DeiT3 rows are +1.9/+0.5/+0.1 percentage points for Tiny/Small/Base. ImageNet-21k then 224px gains are +0.4 Small and +0.3 Base; both +0.2 at 384px. Those numbers conflict with one text claim that gain grows from Small to Base on more data.
- Table 4 has a duplicated `CIFAR-100` header; the first is inferred to be CIFAR-10 from the paper's dataset list. EDIT ties on CIFAR-10 and is lower on DTD by 0.1 points, contrary to the prose claim of improvement on every transfer task.
- The dataset paragraph says ADE20K 20k train/5k validation; standard protocol is 20,210 train/2,000 validation. Treat as a discrepancy/undocumented split.
- Table 5's best result is 51.5 ADE20K multi-scale mIoU with pixel-supervised segmentation. It is not an OCT score and not an image-label-only result.
- The paper reports extra FLOPs; weight sharing saves parameters, not repeated computation. Small gains have no reported seed uncertainty. Some decoder/segmentation attachment details are insufficient for exact reproduction.
- Figure 5 attention progressions for dessert and kitten are qualitative examples, not proof attention is a faithful causal explanation. Recognizing a cat from eyes can still miss most of the cat; this is analogous to diagnostic patch vs complete lesion extent.

## 6. Papers and research literature encountered so far

**Only EDIT received the detailed full-paper walk-through in the previous turn.** The following references have been discussed, linked, or recommended in the study roadmap. Do not tell the user/another model they were all read in depth or experimentally reproduced. Read `docs/RESEARCH_ROADMAP.md`, `docs/STUDY_GUIDE.md` and `docs/EDIT_PAPER_STUDY_GUIDE.md` for context and source links.

### Transformer and representation foundations

| Paper | Why it matters here |
|---|---|
| Vaswani et al., *Attention Is All You Need* (2017), <https://arxiv.org/abs/1706.03762> | Q/K/V attention, multi-head attention and transformer blocks. |
| Dosovitskiy et al., *An Image is Worth 16×16 Words* / ViT (2020/2021), <https://arxiv.org/abs/2010.11929> | Patch tokens and image classification ViT. |
| Touvron et al., *Training Data-Efficient Image Transformers & Distillation through Attention* / DeiT (2021), <https://arxiv.org/abs/2012.12877> | Image transformer training baseline/distillation token. |
| Touvron et al., *Going Deeper with Image Transformers* / CaiT (2021), <https://arxiv.org/abs/2103.17239> | Class-attention separation predates EDIT; important architectural predecessor. |
| Caron et al., *Emerging Properties in Self-Supervised Vision Transformers* / DINO (2021), <https://arxiv.org/abs/2104.14294>; code <https://github.com/facebookresearch/dino> | Self-supervised teacher/student visual features and spatial structure. |
| Bao et al., *BEiT* (2021), <https://arxiv.org/abs/2106.08254> | Masked image-token modeling background. |
| Xue et al., *AdaTape* (2023), paper listed in EDIT bibliography | Adaptive token sequence background. |
| Touvron et al., *DeiT III: Revenge of the ViT* (2022), <https://arxiv.org/abs/2204.07118> | Main training/model baseline for EDIT. |
| Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* (2023), <https://arxiv.org/abs/2304.07193>; code <https://github.com/facebookresearch/dinov2> | Current pretrained backbone and its dense features; self-supervision ≠ OCT lesion labels. |
| Darcet et al., *Vision Transformers Need Registers* (2023/2024), <https://arxiv.org/abs/2309.16588> | High-norm/workspace tokens and dense feature artifacts; related but distinct from CLS sink. |
| Zhai et al., *Scaling Vision Transformers* (2022), CVPR paper referenced by EDIT | Context for model/data scale; not proof of EDIT scaling law. |
| Beyer et al., *Better Plain ViT Baselines for ImageNet-1k* (2022), <https://arxiv.org/abs/2205.01580> | Alternative pooling/baseline controls. |
| Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (2023/ICLR 2024), <https://arxiv.org/abs/2309.17453> | Original language-model sink context; same term does not prove identical visual mechanism. |
| Feng et al., EDIT (2025), <https://arxiv.org/abs/2504.06738v2> | Detailed study in this thread. |

### Weakly supervised localization and segmentation

| Paper | Role and caution |
|---|---|
| Ilse et al., *Attention-based Deep Multiple Instance Learning* (2018), <https://arxiv.org/abs/1802.04712>; code <https://github.com/AMLab-Amsterdam/AttentionDeepMIL> | Image as bag of patches; pooling can locate evidence but attention weights are not calibrated masks. |
| Zhou et al., *Learning Deep Features for Discriminative Localization* / CAM (2015), <https://arxiv.org/abs/1512.04150> | Class-specific spatial evidence from image classification; may cover only discriminative portions. |
| Selvaraju et al., *Grad-CAM* (2016), <https://arxiv.org/abs/1610.02391> | Gradient-based localization; CNN recipe does not transfer blindly to ViT tokens. |
| Ahn & Kwak, *Learning Pixel-level Semantic Affinity with Image-level Supervision* / AffinityNet (2018), <https://arxiv.org/abs/1803.10464>; code <https://github.com/jiwoon-ahn/psa> | Learn affinities and propagate confident localization seeds. |
| Wang et al., *Seed, Expand and Constrain* (2016), <https://arxiv.org/abs/1603.06098> | General WSSS recipe; exact assumptions matter. |
| Wang et al., *SEAM* (2020), <https://arxiv.org/abs/2004.04581> | Equivariance and augmentation consistency for localization. |
| AFA, *Learning Affinity from Attention* (2022), <https://arxiv.org/abs/2203.02664> | Learned semantic affinity from attention; raw attention itself is not a label. |
| Ru et al., *Token Contrast for Weakly-Supervised Semantic Segmentation* / ToCo (2023), <https://arxiv.org/abs/2303.01267>; code <https://github.com/rulixiang/ToCo> | Token diversity/over-smoothing and ViT WSSS. |
| Strudel et al., *Segmenter: Transformer for Semantic Segmentation* (2021), <https://arxiv.org/abs/2105.05633> | Pixel-supervised dense decoder used by EDIT's ADE20K evaluation. |
| Wang et al., *Text-Driven Weakly Supervised OCT Lesion Segmentation with Structural Guidance* (arXiv:2411.12615), <https://arxiv.org/abs/2411.12615> | Directly related OCT WSSS; inspect whether structural layers/external tools introduce mask supervision. |

### OCT, domain adaptation and segmentation

| Paper/resource | Role and caveat |
|---|---|
| *Weakly supervised serous retinal detachment segmentation in SD-OCT images by two-stage learning* (2021), <https://pmc.ncbi.nlm.nih.gov/articles/PMC8086451/> | OCT image-label-to-segmentation example. |
| *Weakly supervised anomaly segmentation in retinal OCT images using an adversarial learning approach* (2021), <https://pmc.ncbi.nlm.nih.gov/articles/PMC8407839/> | Healthy-reference/anomaly route; reconstruction error may be nonpathological. |
| *TSSK-Net: Weakly supervised biomarker localization and segmentation with image-level annotation in retinal OCT images* (2023), <https://doi.org/10.1016/j.compbiomed.2022.106467> | Image-level OCT localization; verify actual supervision and target masks. |
| Zhou et al., *Scene Parsing through ADE20K Dataset* (CVPR 2017), <https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhou_Scene_Parsing_Through_CVPR_2017_paper.pdf> | Dataset protocol; standard counts 20,210/2,000 train/val. |
| Ronneberger et al., *U-Net* (2015), <https://arxiv.org/abs/1505.04597> | Dense encoder-decoder architecture; does not solve missing labels. |
| RETFound, *A foundation model for generalizable disease detection from retinal images* (2023), <https://www.nature.com/articles/s41586-023-06555-x>; code <https://github.com/rmaphoh/RETFound> | Retinal representation/disease detection comparator, not automatically lesion segmentation. |
| MedSAM, <https://github.com/bowang-lab/MedSAM> | Prompted segmentation; prompt provenance and external supervision must be counted. |
| TokenCut, <https://github.com/YangtaoWANG95/TokenCut> | Spectral/feature grouping; a cluster has no disease semantics automatically. |
| Metrics Reloaded (2024), <https://doi.org/10.1038/s41592-023-02151-z> | Select metrics appropriately; report patient-level uncertainty and empty masks. |
| RETOUCH challenge, <https://retouch.grand-challenge.org/> | Fluid segmentation challenge; target classes are not automatically equivalent to Kermany diagnoses. |

### Parameter-efficient tuning and architecture side topics

| Paper/resource | Project relevance |
|---|---|
| Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), <https://arxiv.org/abs/2106.09685>; implementation <https://github.com/microsoft/LoRA> | Low-rank trainable update; one PEFT technique, not an objective. |
| PEFT LoRA docs, <https://huggingface.co/docs/peft/package_reference/lora> | Practical reference; project adapter is implemented natively in MLX. |
| Liu et al., *Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows* (2021), <https://arxiv.org/abs/2103.14030>; implementation <https://github.com/microsoft/Swin-Transformer> | Optional hierarchical/local-attention backbone comparison. No requirement to implement from scratch; compare pretrained-to-pretrained if making an experiment. |
| BART (Lewis et al., 2020), T5 (Raffel et al., 2020), UL2 (Tay et al., 2023) | Encoder-decoder language context cited in EDIT, not central to OCT experiments. |
| DETR, Perceiver/Perceiver IO, ViDT, Memory Transformer/Recurrent Memory Transformer, learnable-memory tuning | Query/memory-token precedents cited in EDIT; supporting context rather than current OCT methods. |
| Faithfulness of ViT Explanations; Chefer et al., *Transformer Interpretability Beyond Attention Visualization*; Abnar & Zuidema, *Quantifying Attention Flow in Transformers*; transformer explainability review | Motivation to assess explanations beyond raw attention maps. See EDIT references 42–45 and paper bibliography. |

Videos/textbooks are learning resources, not research papers. Roadmap links include 3Blue1Brown (linear algebra, calculus and neural networks), MIT 18.06/SVD, *Mathematics for Machine Learning*, Seeing Theory, CampusX 100 Days of Deep Learning, Karpathy micrograd, Dive into Deep Learning, CS231n, PyTorch docs, MLX docs, AAO OCT introduction and EyeWiki. Their exact links are in `docs/RESEARCH_ROADMAP.md`.

## 7. Topics already requested for teaching

The user specifically asked for detailed instruction in rank of a matrix, SVD, LoRA adapters on DINOv2, PEFT, and Swin Transformers (including why someone might implement them from scratch). `docs/STUDY_GUIDE.md` contains the in-depth math and examples, including:

- Rank as dimension of the image/column space and independent information; exact rank versus numerical/effective rank.
- SVD (A=U\Sigma V^T), geometric rotation/stretch/rotation view, low-rank truncation and PCA connection. Low-rank approximation is not the same as LoRA's low-rank weight update.
- LoRA (W'=W+(\alpha/r)BA), adapter shapes/parameter accounting, frozen base, initialization, gradient flow, merge and Q/V target choice.
- PEFT as a family; LoRA is one member. Fewer trainable parameters does not automatically mean proportional activation memory or speed savings.
- Swin local-window attention, shift, masks, patch merging and hierarchical features. The user need not reimplement Swin unless the research question or framework requires it; an official pretrained implementation exists. Randomly initialized Swin vs pretrained DINOv2 would confound architecture with pretraining.
- Why WSSS is underdetermined, MIL/CAM, pseudo-label uncertainty, consistency, normalization, patient leakage, Dice/IoU and study sequence.

The earlier meeting prep also asked for a concise mind map and basics through highly detailed algebra. Current next LLM should offer an intuitive short recap first when asked, then let the user choose deeper derivations; don't return another shallow summary if they explicitly ask for detail.

## 8. Code inventory (current source, scripts, configuration and tests)

The current code files are listed below so a new assistant can inspect the actual implementation rather than infer it from this note. `docs/FILES.md` is the repository's longer maintained map.

| File/group | Current purpose |
|---|---|
| `src/oct_dinov2_mlx/preprocessing.py` | RGB conversion, bicubic shortest-side resize, center crop, ImageNet or unit normalization. |
| `src/oct_dinov2_mlx/pretrained.py` | Frozen HF/PyTorch DINOv2 loader and extraction, device selection, strict pinned checkpoint validation/self-test. |
| `src/oct_dinov2_mlx/backbone.py` | MLX DINOv2 extractor, pinned checkpoint identity/schema validation, patch/CLS outputs. |
| `src/oct_dinov2_mlx/mlx_model.py` | Differentiable positional embedding resizing for MLX CPU/Metal; preserves native checkpoint naming. |
| `src/oct_dinov2_mlx/inspection.py` | Single-image attention capture, feature similarity/correlation, normalization ablation, integrity-checked inspection outputs. |
| `src/oct_dinov2_mlx/dashboard.py` | Standalone HTML browser dashboard, embeds image crop/arrays and draws interactive canvases/maps. |
| `src/oct_dinov2_mlx/representations.py` | Exports per-scan CLS vector, dense patches, reshaped grid and crop geometry/provenance. |
| `src/oct_dinov2_mlx/cache.py` | Sharded feature cache, identity/checksum, locking, resume and reuse. Cache only stays valid for a fixed model and preprocessing contract. |
| `src/oct_dinov2_mlx/data.py` | Local-first dataset resolution, KaggleHub fallback, split/class records, lazy image decoding and integrity checks. |
| `src/oct_dinov2_mlx/config.py` | YAML validation and path/environment overrides. |
| `src/oct_dinov2_mlx/common.py` | Hashing, atomic JSON, environment report, optional MLX platform checks. |
| `src/oct_dinov2_mlx/pipeline.py` | Dataset, optional adaptation and extraction orchestration. |
| `src/oct_dinov2_mlx/cli.py` | Default `test`/`run`/`show` baseline commands and bounded defaults. |
| `src/oct_dinov2_mlx/research_cli.py` | `inspect` and optional LoRA/full teacher/student adaptation commands. |
| `src/oct_dinov2_mlx/mlx_cpu_cli.py` | Explicit native MLX CPU self-test, bounded run/show functionality. |
| `src/oct_dinov2_mlx/finetuning.py` | Optional MLX self-supervised student/teacher optimization, SSL heads, EMA, resume. |
| `src/oct_dinov2_mlx/adaptation.py` | Immutable training contract, adapted checkpoint identity/loading. |
| `src/oct_dinov2_mlx/augmentations.py` | Paired augmented views and patch masks for optional teacher/student SSL. |
| `src/oct_dinov2_mlx/lora.py` | MLX query/value low-rank adapters, trainable parameter selection and merged export. |
| `src/oct_dinov2_mlx/localization.py` | Future localization interface/patch-grid conversion, not a validated lesion method. |
| `src/oct_dinov2_mlx/__init__.py` | Package metadata/version. |
| `run_pipeline.py`, `oct.py`, `mlx_cpu.py`, `oct.sh` | User-facing entry points/wrappers for portable default pipeline, optional MLX CPU, and simple shell command flow. Inspect README for current canonical commands. |
| `dataset_loader.py`, `dino_oct_cam.py`, `train_classifier.py` | Independent preserved prototypes; not active in current run path. Legacy dependencies live in `requirements-legacy.txt`. |
| `dino/` | Original upstream DINO Git submodule, original commit and license; historical reference, not a dependency of the new pipeline. |
| `scripts/export_dense.py`, `scripts/show_features.py` | Lower-level feature export/preview tools. |
| `scripts/create_synthetic_smoke.py` | Explicitly artificial fixture creation. |
| `scripts/verify_parity.py` | Optional native/reference model parity utility; environment-specific. |
| `scripts/learn_linear_algebra.py` | Self-contained rank/SVD/LoRA numerical study examples. |
| `configs/smoke_test.yaml` | Small bounded, no-dataset-download smoke defaults. |
| `configs/default.yaml` | Full dataset/config path and optional KaggleHub behavior. |
| `requirements.txt`, `requirements-mlx.txt`, `requirements-mlx-cpu.txt`, `requirements-legacy.txt` | Separated default, MLX Mac, MLX CPU and historical dependencies. |
| `pyproject.toml` | Project metadata, optional dependencies, test markers and Windows pytest config. |
| `tests/` | Data, cache, CLI, dense export, pretrained baseline, inspection, LoRA, MLX CPU/Metal adaptation, positions and shell wrapper regression coverage. Some real-weight/native tests are explicitly opt-in or run in separate CI workflows. |
| `.github/workflows/portable-tests.yml` | Portable offline Windows/Linux tests. |
| `.github/workflows/baseline-tests.yml` | Real pretrained baseline on Windows/Linux/macOS CPU. |
| `.github/workflows/mlx-cpu-tests.yml` | Real MLX CPU tests on Windows/macOS CPU. |

The active scope no longer contains a binary classifier training/evaluation branch in the new default pipeline. If another assistant sees old classifier files or historical docs/commit messages, it must not infer that the current entry point runs them.

## 9. Validation evidence that exists

Read `docs/RESEARCH_VALIDATION.md`, `docs/VALIDATION.md`, `docs/MLX_CPU_VALIDATION.json`, `docs/BASELINE_VALIDATION.json` and related records before repeating claims. Summary of evidence documented locally:

- Default pretrained PyTorch baseline ran on local Windows CPU/Python 3.14.5, loaded verified ~89 MB DINOv2 checkpoint, self-tested artificial inputs and extracted 12 actual local OCT images with no dataset download. Features were `(384,)`, `(256,384)`, `(16,16,384)`. Re-run reused cache.
- Explicit MLX 0.32.4 and mlx-cpu 0.32.4 ran natively on Windows CPU. Real DINOv2 inference, extraction for 12 local OCT scans and cache reuse completed. Native MLX tests covered gradients and adaptation; numerical parity to PyTorch passed at declared tolerances. A complete environment run and focused native runs are recorded in docs.
- Four local OCT one-step adaptation conditions were run: LoRA/full × ImageNet mean/std/unit input scaling. Each used a tiny training selection and exported features; this verifies plumbing only. Equal initial losses do not show one normalization is better. No efficacy conclusion is justified.
- LoRA rank 8 Q/V adapter trainable backbone count is 147,456 vs full backbone 22,056,576 for this exact ViT-S/14 implementation. Including SSL heads differs; don't present one count as universal.
- Attention and final patch/CLS features from same real OCT scan were compared between native MLX and PyTorch with small differences within tolerances. Real attention row-sum/finite checks and NPZ round trips passed.
- Local Opera dashboard interaction checks exist in `docs/RESEARCH_VALIDATION.md`.
- Published CI evidence on prior code commit `96bec10` is linked in that record: Mac 15 ARM64 MLX 100 passed/2 skipped, Windows MLX 100 passed/2 skipped, portable Windows/Linux passed; separate pretrained baseline workflow passed Mac/Windows/Linux CPU. Current HEAD `93c5f09` is documented as a docs-only commit following that code commit. No claim here that the latest local uncommitted documentation is published.
- The original Mac fine-tuning error wasn't reported by professor; earlier local review found/fixed a differentiability issue in MLX positional embedding resize. Current workflow evidence is in docs. Do not claim the exact professor machine has passed.

None of this establishes full-dataset runtime, a converged OCT adaptation, best normalization, segmentation performance, patient independence, clinical value, or quality of future masks. The current locally recorded checks already provide meaningful evidence; do not rerun expensive work without a reason.

## 10. Project decisions, current dashboard follow-ups and proposed research order

The user's requested next investigations across meetings were:

1. Visual analysis of how each patch relates to the others. Be precise whether the plot shows attention or feature cosine/Pearson. For EDIT's hypothesis, directly quantify patch-query → CLS-key mass, not only CLS-query → patch-key heatmaps. Extend to every layer/head/case if an experiment is justified.
2. Compare LoRA-based adaptation with full fine-tuning. Previously agreed objective for the current option is self-supervised teacher–student adaptation on training images only. It is not image-label WSSS or a disease-classifier objective.
3. Locate normalization in code and compare pretrained mean/std vs RGB/255-only inputs. Current normalization is in `preprocessing.py`; adaptation applies the selected normalization after augmentation and before teacher and student. Match the image crop/weights in ablations. Distinguish input scaling, LayerNorm, and L2 descriptor normalization.
4. Sanity check with random/unrelated/real images and inspect output finiteness/shapes. Random noise can produce structured activations; it tests plumbing, not semantic recognition.
5. Keep frozen pretrained DINOv2 as a baseline, then compare self-supervised LoRA/full adapted features.
6. Add genuine image-label-conditioned weak localization only as a planned later method (for example MIL, class activation/gradient evidence, confident pseudo-labels, affinity/consistency and a mask decoder). These are separate decisions with separate ablations, not features assumed to exist.

Recommended scientific sequence:

1. Ask the professor to define the actual lesion target/ontology, image-vs-volume prediction unit, label-to-lesion relation, allowed external supervision, split policy and compute budget.
2. Audit local dataset provenance/patient identifiers, class balance, duplicates and splits. Keep related scans from a patient in one partition.
3. Reproduce a frozen pretrained baseline on bounded local scans; save config/model identity/crop geometry and attention/feature arrays. No full data download during initial smoke.
4. Establish whether the alleged CLS incoming sink is present in this DINOv2 checkpoint on OCT across all layers/heads and normal/disease/unrelated controls. Report distributions, not cherry-picked dashboard examples.
5. Compare pooling/reader/architecture interventions fairly: frozen baseline, a separately trained readout, attention diagnostic, and a retrained patch-only/EDIT-inspired encoder if resources warrant. Separate extra compute/capacity from claimed cause.
6. If proceeding to WSSS, define how image labels supervise spatial evidence. A MIL/CAM objective can be an internal training signal even though the research deliverable is segmentation; classification-only success does not imply mask quality.
7. Build reliable foreground/background seeds and preserve uncertain/ignored patches; test propagation, consistency, affinities and anatomical constraints one at a time. Avoid forcing all unknown locations to background.
8. Compare frozen, LoRA and full adaptation under matched splits, data, objective, crop, normalization, seeds and update/compute budget. Re-extract features when backbone changes; do not reuse stale caches.
9. Evaluate precise boundaries against independent held-out expert masks or a clearly described compatible annotated cohort. Image-label-only training is compatible with mask-based testing. Never use final test masks for threshold/model selection. If there are no masks anywhere, do not claim quantitative precise segmentation.
10. Report per-case/per-class Dice/IoU, sensitivity/false positive burden, boundary metrics when valid, normal-control behavior, patient-level uncertainty, runtime/memory and failure cases. Define empty-mask conventions.
11. Prepare public paper/code/data artifacts with provenance, privacy, licensing, repeatable configs and a transparent account of external pretraining/supervision. Do not publish source changes automatically; prior GitHub pushes were explicit user-authorized in an earlier conversation, but publishing this new context/doc revision still needs a separate decision unless explicitly requested.

Ideas like self-supervised adaptation, LoRA, full tuning, Swin, RETFound, TokenCut, text guidance and mask models are candidate comparisons, not mutually required steps. Swin need not be rebuilt from scratch: official reference implementations exist. A comparison between randomly initialized Swin and pretrained DINOv2 would confound architecture with pretraining.

## 11. Current study artifacts and repository status

Existing project reference docs include `README.md`, `docs/USAGE.md`, `docs/FILES.md`, `docs/STUDY_GUIDE.md`, `docs/MEETING.md`, `docs/RESEARCH_WORKFLOW.md`, `docs/RESEARCH_ROADMAP.md`, `docs/RESEARCH_VALIDATION.md`, `docs/VALIDATION.md`, `docs/FINETUNING.md`, `docs/MLX_CPU.md`, plus JSON validation/audit reports. The study roadmap was drafted in the prior conversation. `docs/EDIT_PAPER_STUDY_GUIDE.md` was added during the preceding EDIT-paper explanation.

At the time inspected before writing this handoff, `git status --short` showed `docs/RESEARCH_ROADMAP.md` and `docs/EDIT_PAPER_STUDY_GUIDE.md` as untracked. This newly written `docs/PROJECT_HANDOFF_CONTEXT.md` is also new local documentation and should be checked in `git status` before any publish step. The new three educational EDIT visuals are under the thread visualization path:

`C:\Users\Arpit\.codex\visualizations\2026\10\19\01a152eb-3c8c-7bc3-b3fc-9ef603a0b06c\`

They comprise a synthetic CLS softmax sink slider, a synthetic lesion evidence/threshold grid, and an attention routing diagram. They are chat visuals outside the GitHub repo. The paper PDF/text and temporary validation scripts/state files in `outputs/paper-edit/` are gitignored. The inline visuals were checked for arithmetic/control updates and the standard attention chart payload, but rendering/browser layout of those new inline teaching visuals was not checked. Do not represent them as repository dashboard features.

To hand this context to another LLM, give it this file and ask it first to read `README.md`, `docs/FILES.md`, `docs/RESEARCH_VALIDATION.md`, `docs/RESEARCH_ROADMAP.md`, `docs/STUDY_GUIDE.md` and (for EDIT) `docs/EDIT_PAPER_STUDY_GUIDE.md`; then inspect the current git status and relevant source before changing anything. Ask it to keep facts, proposals and unverified claims separate.

Suggested opening instruction for the other LLM:

> Read `docs/PROJECT_HANDOFF_CONTEXT.md` as project background, then verify its current-state claims from the working repository and the linked docs/source. Preserve the distinction between the implemented pretrained/SSL dense-feature pipeline and the future image-label-supervised segmentation objective. Explain the work in beginner-friendly language with exact shapes, commands and output paths. Do not claim attention is a segmentation mask, do not count proposals as implemented, do not download the full Kermany dataset during a smoke test, and do not push/publish without an explicit current instruction. Before recommending another experiment, state its hypothesis, controls, supervision, splits, metrics, expected artifact and main failure modes.
