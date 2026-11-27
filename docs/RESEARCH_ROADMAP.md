**Learning roadmap: image-label-supervised OCT lesion segmentation**

Prepared 17 November 2026. This is a curated curriculum for this project, not an exhaustive literature review or a claim about the latest best method. Links were checked against original papers, author repositories, official course pages, or professional ophthalmology resources. Some papers are available only as publisher abstracts; read their full methods before claiming reproduction. The CampusX playlist can encounter a YouTube consent page; its official course repository is also linked.

Plan for roughly 12–15 focused hours per week over 20 weeks. These are planning estimates, not a promise of research readiness or publication. Extend a stage until you can complete its practical checkpoint without copying. You can start contributing small data audits and reproducibility checks in week one.

**1. Understand the actual question before selecting another model.**

Your professor's question is: can we learn to outline diseased regions in OCT scans when training supplies only image diagnoses, not pixel masks?

An image diagnosis is like a label saying “this room contains a damaged object.” Segmentation asks which object, which part of it, and the exact boundary of the damage. A model could recognize the room from a correlated wall color without ever locating the damage. This is why excellent image classification can coexist with poor segmentation.

Let X_i be scan i and y_i its image label. A training example contains (X_i,y_i). A mask M_i would assign a tissue/lesion class to each pixel, but is missing during training. We want a function f_theta(X_i) that produces that mask; theta denotes learnable model parameters.

Even in the simplified binary rule y=max(M), a one-pixel positive mask, the correct lesion mask, and an all-positive mask produce the same positive image label. The image label alone therefore cannot uniquely determine the desired mask. The experiment needs useful assumptions: pretrained visual representations, image-label-driven localization, spatial consistency, normal-reference information, or anatomical constraints. Each assumption needs testing.

Four distinctions to explain confidently:

| Term | What training observes | Typical task |
|---|---|---|
| Self-supervised representation learning | Images and automatically constructed targets | Learn useful features without disease-label loss |
| Image-level weak supervision | Image diagnoses, without training pixel masks | Learn image-grounded semantic evidence and possible lesion masks |
| Semi-supervised segmentation | Some true pixel masks and some images without masks | Use labeled and unlabeled scans together |
| Fully supervised segmentation | Pixel masks for training images | Learn a direct image-to-mask mapping |

An external model pretrained on masks supplies additional prior supervision even if your local OCT training uses only image tags. Record that explicitly. Do not compare a point-, box-, or mask-supervised method as if it used only diagnosis labels.

Our repository currently implements feature extraction, patch inspection, and optional self-supervised LoRA/full adaptation. It does not yet implement or validate the full image-label-to-lesion-mask system. Self-supervised adaptation does not use the disease labels in its loss. The dashboard helps inspect representations; it cannot supply semantic lesion identity by itself.

The old “dense features only” milestone and the final segmentation objective are different stages. A later segmentation method may need an auxiliary image-label prediction/MIL objective. Its purpose would be to connect features to disease evidence, even though classification is not the final deliverable. This roadmap proposes that investigation; it does not add a classifier to the current pipeline.

**2. Write a one-page task specification with your professor.**

Resolve these before running large experiments:

1. What precisely counts as a target: any abnormal region, a named fluid compartment, drusen, or another agreed lesion?
2. Is the desired mask binary or multiclass? Can multiple lesion types coexist in one scan?
3. Does each diagnosis label reliably imply the presence of the target lesion? What exceptions exist?
4. Is the unit of prediction a B-scan or an OCT volume? Are adjacent slices and patient identifiers available?
5. How will boundaries be evaluated? Can clinicians annotate a small independent validation/test subset, or is a suitably matched annotated dataset available?
6. Are anatomy models, externally supervised weights, or other datasets allowed? Record their supervision and possible overlap.
7. What is the compute budget and the intended release: model, code, features, or some combination?

Kermany's original data page describes CNV, DME, DRUSEN and NORMAL image directories and its original patient-independent train/test split. It also documents a patient-ID filename convention. That is evidence about the original release, not proof that every repackaging or your local validation partition preserves independence. Audit the actual copy before asserting it. [Original dataset description](https://data.mendeley.com/datasets/rscbjbr9sj/2)

Diagnosis labels and pixel classes are not interchangeable. RETOUCH, for example, addresses fluid categories; it is not automatically a pixel-mask counterpart of the four Kermany image classes. Check target compatibility and the challenge's access/use rules before selecting it. [RETOUCH](https://retouch.grand-challenge.org/) · [Tasks](https://retouch.grand-challenge.org/Details/) · [Rules](https://retouch.grand-challenge.org/Rules/)

**3. The study sequence and what to produce.**

| Suggested period | Main study | Concrete deliverable |
|---|---|---|
| Week 1 | Task definition, OCT basics, Python/tensor audit | Task specification and data provenance sheet |
| Weeks 2–4 | Linear algebra, calculus, probability | Hand calculations and small NumPy notebooks |
| Weeks 5–6 | Neural networks, optimization, autograd | A tiny model you can train and debug yourself |
| Weeks 7–8 | Images, CNNs, segmentation, metrics | Toy image-to-mask exercise with correct evaluation |
| Weeks 9–10 | Attention, ViT, patch geometry | A tiny attention implementation and tensor-shape trace |
| Weeks 11–12 | DINO, iBOT, DINOv2, normalization | Explain the current backbone and SSL training objective |
| Weeks 13–15 | MIL, CAM, affinity, pseudo-labels, OCT WSSS | A small reproducible localization baseline and failure notebook |
| Week 16 | PEFT, LoRA, full adaptation | Controlled adaptation plan and verified parameter accounting |
| Weeks 17–20 | Evaluation, ablations, reproduction, candidate contribution | Evidence-based baseline report and next-experiment proposal |

OCT interpretation and evaluation design run throughout. Do not postpone patient splitting or the evaluation agreement until week 17. Swin, spectral methods and text-guided approaches are optional branches after the core path.

**4. Learn to manipulate the objects your code actually uses.**

Study Python functions/classes, dictionaries, file paths, exceptions, environments, array indexing, broadcasting, matrix multiplication, reshaping, axis transposition, random seeds and plotting. Learn NumPy first, then PyTorch tensors and autograd. Add MLX after the training concepts are clear; most reference papers and educational examples use PyTorch.

Resources: [CS231n Python/NumPy and neural-network notes](https://cs231n.github.io/) · [Official PyTorch beginner sequence](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) · [Official MLX documentation](https://ml-explore.github.io/mlx/build/html/index.html).

Exercises:

- Load one local OCT image. Print size, dtype, minimum and maximum. Display the original and actual model crop side by side.
- Explain why grayscale-to-RGB replication changes tensor shape without adding independent color information.
- Load a saved feature file. Verify that patches[16*r+c] equals spatial_grid[r,c].
- Compute cosine similarity for two descriptors, then all 256-by-256 patch pairs.
- Reproduce the dashboard's selected-patch cosine map in a notebook.
- Modify one normalization setting and predict which arrays should change.

Checkpoint: given shapes (1,224,224,3), (1,3,224,224), (256,384), and (16,16,384), explain every axis and show which conversions preserve spatial ordering. Explain why a reshape cannot generally replace a transpose.

Read these local files in order: preprocessing.py, representations.py, pretrained.py, inspection.py, cache.py. Learn the cache identity: model/checkpoint, preprocessing and selected data must agree before features are reused. Features cannot stay fixed while an internal backbone is being optimized; caching is reusable after a model is fixed, or across experiments that keep that backbone fixed.

**5. Build mathematical intuition, then calculation fluency.**

Start with [3Blue1Brown's linear algebra series](https://www.3blue1brown.com/?topic=linear-algebra), then use [Gilbert Strang's MIT 18.06 lectures and exercises](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) for depth. Use [Mathematics for Machine Learning](https://mml-book.github.io/) as a written reference: linear algebra, analytic geometry, matrix decompositions, vector calculus, probability and optimization. Use [3Blue1Brown calculus](https://www.3blue1brown.com/?topic=calculus) for derivatives and chain-rule intuition, and [Seeing Theory](https://seeing-theory.brown.edu/) for probability visualizations.

| Mathematical topic | Learn specifically | Project connection | Required exercise |
|---|---|---|---|
| Scalars, vectors, tensors | Shape, indexing, axes, units | Images and feature arrays | Annotate every axis of one forward pass |
| Dot products and norms | Length, angle, weighted sums | Similarity and attention | Calculate dot product and cosine by hand |
| Matrices | Linear maps, transpose, multiplication | Learned projections | Multiply a 2-by-3 matrix by a 3-vector |
| Span, independence, rank | Independent directions and null space | Low-rank adapters | Explain why nonzero entries do not determine rank |
| Eigenvalues/eigenvectors | Directions preserved by a transformation | PCA and optional graph methods | Check Av=lambda*v numerically |
| SVD | A=U Sigma V^T, orthogonality, singular values | Low-rank approximation and LoRA intuition | Reconstruct a matrix with 1, 2, then all singular components |
| PCA | Centering, variance, principal directions | Inspect feature variation | Fit PCA on a defined reference set; reuse that basis for comparisons |
| Derivatives | Partial derivatives, gradients, chain rule | Training and autograd | Derive a two-layer scalar network gradient |
| Probability | Conditional probability, expectation, variance | Predictions, uncertainty, sampling | Distinguish P(label|image) from a pixel-label probability |
| Information measures | Logarithms, entropy, cross-entropy, KL | Classification and distillation | Compare loss for confident-correct and confident-wrong outputs |
| Optimization | SGD, momentum, AdamW, learning rates | Backbone adaptation | Plot loss under too-small and too-large learning rates |
| Statistics | Sampling unit, confidence intervals, paired comparisons | Reliable research claims | Explain why adjacent slices are not independent patients |

Everyday anchors: rank counts independent pieces of information, not how many numbers were written down; SVD describes a transformation as changes of coordinates plus stretching; a gradient tells you which local parameter change increases a quantity fastest; cross-entropy penalizes assigning too little probability to the target.

For rank and SVD, start with A=[[1,2],[2,4]]. Its rows contain one independent direction. Then perturb one entry and see how the smaller singular value changes. Understand exact rank versus numerically effective rank. For SVD compression, report reconstruction error, not only a visually plausible reconstruction.

For every equation, write a symbol table, shape table, a numerical example, and the variable with respect to which a derivative is taken. Learn the symbols R, element-of, sum, norm, transpose, expectation, partial derivative, gradient, argmax and proportional-to. Do not read past an unexplained symbol.

Our existing STUDY_GUIDE.md and scripts/learn_linear_algebra.py are supplementary worked examples. They are not substitutes for solving exercises yourself.

Checkpoint: derive cosine similarity; explain rank(BA)<=r; distinguish SVD truncation from learning a low-rank update. LoRA does not normally compute an SVD of the pretrained weight matrix.

**6. Learn how a model learns, including how training can fail.**

Use [CampusX: 100 Days of Deep Learning](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn) with its [official code repository](https://github.com/campusx-official/100-days-of-deep-learning). Prioritize perceptrons, MLPs, backpropagation, activations, initialization, optimizers, overfitting, regularization, CNNs and attention. You do not need to finish every RNN/LSTM or NLP topic before this project.

Use [3Blue1Brown neural-network lessons](https://www.3blue1brown.com/?topic=neural-networks) for visual intuition. Then code along with [Karpathy's micrograd lesson](https://www.youtube.com/watch?v=VMj-3S1tku0) and read [micrograd](https://github.com/karpathy/micrograd). For a written treatment with runnable examples, use selected preliminaries, MLP, CNN, attention and optimization material from [Dive into Deep Learning](https://d2l.ai/). The [Stanford CS231n course](https://cs231n.stanford.edu/schedule.html) supplies deeper computer-vision lecture slides; its current video access may require a Stanford login, so use public notes when needed.

Understand logits versus probabilities; softmax versus sigmoid; multiclass versus multilabel targets; forward/backward/optimizer steps; train/eval mode; gradient accumulation; frozen versus trainable parameters; minibatches; weight decay; validation; distribution shift; class imbalance; and checkpoint restoration.

Build a tiny model on artificial data. First overfit a handful of examples intentionally. Then create held-out examples and observe overfitting. Compare autograd with finite differences for a small parameter. Reproduce a saved prediction after reloading. Introduce a wrong label and observe the effect.

Checkpoint: without copying a training script, write a training loop, explain each line, and diagnose a model with zero gradients. Explain why lowering training loss does not prove generalization.

**7. Learn what OCT structures and segmentation outputs mean.**

Use the [AAO introduction to OCT interpretation](https://www.aao.org/young-ophthalmologists/yo-info/article/3-steps-to-interpret-octs) and [EyeWiki OCT reference](https://eyewiki.org/Optical_Coherence_Tomography). Study A-scan/B-scan/volume, retinal layer orientation, RPE, fluid compartments, drusen, signal intensity, speckle, shadowing, acquisition artifacts, and device variation. Have a clinician validate your understanding of ambiguous examples; do not invent lesion masks from intuition alone.

Create a vocabulary sheet distinguishing image diagnosis, lesion type, anatomical layer and acquisition artifact. Draw a few schematic examples and list uncertainties. This is an educational exercise, not ground-truth annotation.

Learn convolution, receptive field, stride, padding, pooling, encoder/decoder, skip connections, feature pyramid, interpolation, binary/multiclass segmentation and connected components. Read [U-Net](https://arxiv.org/abs/1505.04597) to understand how high-resolution detail is combined with context. U-Net is an architecture, not a solution to missing training labels.

Practice segmentation on synthetic shapes with known masks. Compute cross-entropy, Dice and IoU. Downsample a thin shape to a 16-by-16 grid and upsample it again. Observe information loss. Compare nearest-neighbor versus bilinear interpolation for labels and continuous scores.

For this repository, a 16-by-16 feature grid is anchored to the 224-by-224 crop. Simply enlarging its scores does not recover lost lesion boundaries. A center crop may exclude relevant pathology. Resolution, field of view, coordinate transforms and a suitable decoder/refinement procedure are research decisions. Existing weights/configuration checks must be respected when experimenting with other resolutions.

Checkpoint: distinguish a feature map, attention map, class score map, pseudo-mask, probability map and evaluated segmentation. State which are currently saved by our code.

**8. Understand transformers well enough to trace one image.**

Watch the transformer and attention lessons in the [3Blue1Brown neural-network series](https://www.3blue1brown.com/?topic=neural-networks). Read [Attention Is All You Need](https://arxiv.org/abs/1706.03762), concentrating on scaled dot-product attention, multi-head attention and residual blocks; then read [Vision Transformer](https://arxiv.org/abs/2010.11929).

Study patch embedding, positional embedding, CLS token, Q/K/V projections, softmax axis, residual additions, MLP, LayerNorm and the distinction between token count and embedding dimension.

For the current ViT-S/14 at 224 pixels: 16*16=256 image tokens; adding CLS gives 257; each token has 384 channels; six heads have 64 channels each. Trace an attention block:

    Tokens Z:             [B,257,384]
    Q, K, V per head:     [B,6,257,64]
    A=softmax(Q K^T/8):   [B,6,257,257]
    A V:                 [B,6,257,64]
    Combined output:     [B,257,384]

B is batch size; transpose is over the last two axes; 8=sqrt(64); softmax is across key positions. Attention probabilities A and head outputs A V are different tensors. Final patch descriptors come after more operations, including the final normalization.

Build a tiny example with three tokens and two channels. Compute every Q/K/V element, score, softmax denominator and weighted output manually. Verify rows sum to one and A need not be symmetric. Change only one token and inspect what changes. Then relate the same operations to inspection.py.

Checkpoint: explain every dashboard control, why cosine is symmetric, why attention can be asymmetric, and why different color scaling can mislead comparisons. Attention is not automatically a faithful causal explanation or a lesion mask.

**9. Understand DINO-family self-supervision and our adaptation.**

Read in this order:

1. [DINO: Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294): teacher/student learning and the emergence of useful features. [Official code](https://github.com/facebookresearch/dino).
2. [iBOT: Image BERT Pre-Training with Online Tokenizer](https://arxiv.org/abs/2111.07832): token-level learning and masked patch prediction. [Official code](https://github.com/bytedance/ibot).
3. [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193): the combined representation-learning system, training recipe and evaluation. [Official code](https://github.com/facebookresearch/dinov2).

Study augmentation/view construction, global/local information, teacher stop-gradient, exponential moving averages, temperature, centering, sharpening, collapse, projection heads, global/patch losses, masking, and the difference between a prototype index and a disease class.

Work through an EMA example: teacher=.9*old_teacher+.1*student. With old_teacher=2 and student=5, the new value is 2.3. Then explain why the teacher follows the student slowly and why no backpropagation through the teacher is required in this scheme.

Study a two-prototype softmax with different temperatures. Inspect uniform outputs versus identical confident outputs for all images: both can represent undesirable learning outcomes in different ways. Monitor diversity, entropy, gradient norms, feature spread and downstream behavior, not loss alone.

Our optional adaptation is a simplified DINO/iBOT-style teacher/student objective, not Meta's complete DINOv2 pretraining recipe. Read finetuning.py, augmentations.py and adaptation.py with that distinction in mind. Identify exactly which views share geometry, which patches are masked, which targets are detached, and how teacher parameters are updated.

Checkpoint: draw the computational graph with gradient arrows. Explain why improved SSL loss does not establish improved lesion segmentation and why disease semantics still require another mechanism.

**10. Learn image-level weak supervision: the missing bridge.**

The conceptual pipeline worth understanding is:

    OCT image -> dense features -> image-label-grounded spatial evidence
              -> confident foreground/background/unknown seeds
              -> refinement or propagation -> pseudo-mask
              -> segmentation learning -> independent evaluation

This is a candidate design family, not a guaranteed successful solution or a description of completed code.

Study multiple-instance learning (MIL) first. The image is a bag and its patches are instances. An image-level label constrains the bag without specifying every instance. Read [Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712) and its [author implementation](https://github.com/AMLab-Amsterdam/AttentionDeepMIL). Understand max, mean, top-k and learned-attention pooling. Max pooling may learn only the most discriminative patch; averaging may dilute a small lesion. Attention pooling weights are not automatically calibrated lesion probabilities.

Next read [CAM: Learning Deep Features for Discriminative Localization](https://arxiv.org/abs/1512.04150) and [Grad-CAM](https://arxiv.org/abs/1610.02391). Study how an image-label task can produce class-related spatial evidence and why evidence sufficient for recognition may cover only part of an object. Read the original methods before treating a generic attention map as CAM. A ViT implementation needs appropriate token/gradient handling rather than blindly copying a CNN recipe.

Then study propagation and consistency:

- [AffinityNet: Learning Pixel-level Semantic Affinity with Image-level Supervision](https://arxiv.org/abs/1803.10464), [author code](https://github.com/jiwoon-ahn/psa): how confident seeds and learned relationships can support spatial label propagation.
- [SEAM](https://arxiv.org/abs/2004.04581): why maps should transform consistently when input geometry changes, and why correlation-based refinement can help.
- [AFA: Learning Affinity from Attention](https://arxiv.org/abs/2203.02664): a direct conceptual bridge between transformer attention and learned semantic affinity. It learns a mechanism; it does not establish that raw attention equals lesion membership.
- [ToCo: Token Contrast for Weakly-Supervised Semantic Segmentation](https://arxiv.org/abs/2303.01267), [author code](https://github.com/rulixiang/ToCo): study token diversity, over-smoothing and uncertain regions. This is particularly relevant to interpreting all-pairs patch maps.

Learn graph nodes/edges, affinity matrices, row normalization, random walks, graph Laplacians, local neighborhoods, seed confidence, ignore regions, class imbalance, pseudo-label confirmation bias and augmentation equivariance. Spectral decomposition/normalized cuts can wait until you investigate the optional TokenCut branch.

Exercises: create four feature vectors with known pairwise similarities; build a nonnegative affinity graph; propagate two class seeds; construct a case where propagation leaks across a real boundary. Use two confidence thresholds so ambiguous locations remain unknown instead of becoming forced background. Explain how false seeds can grow into convincing but wrong masks.

A possible first learning experiment is a frozen-DINO patch scorer with an image-label aggregation loss. It is a proposal, not an approved lesion ontology or an established baseline result. Keep data selection, seed generation and evaluation explicit. Diagnose labels might not satisfy the simple MIL assumption for a particular target lesion; test that assumption with your supervisor.

Checkpoint: explain where image labels enter the loss, how a spatial map is obtained, what creates pseudo-labels, what information is external, and why each step can fail. Do this before choosing LoRA rank or a complex decoder.

**11. Read OCT-specific work alongside the general methods.**

| Paper | Why it belongs in this project | What to audit |
|---|---|---|
| [Weakly supervised serous retinal detachment segmentation in SD-OCT images by two-stage learning (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8086451/) | A concrete image-label-to-segmentation OCT example | Exact target, pseudo-label construction, data split and evaluation masks |
| [Weakly supervised anomaly segmentation in retinal OCT images using an adversarial learning approach (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8407839/) | An alternative anomaly/healthy-reference route | Whether residuals indicate pathology, reconstruction artifacts, or normal variation |
| [TSSK-Net: Weakly supervised biomarker localization and segmentation with image-level annotation in retinal OCT images (2023)](https://doi.org/10.1016/j.compbiomed.2022.106467) | Directly relevant biomarker localization with image-level supervision | SSL pretraining versus label-based stages; obtain full text through the university if needed |
| [Text-Driven Weakly Supervised OCT Lesion Segmentation with Structural Guidance](https://arxiv.org/abs/2411.12615) | A later structural/text-guided approach; arXiv first posted 2024 and revised 2025 | Source of layer segmentations, external models, text construction, and actual supervision budget |
| [RETFound: A foundation model for generalizable disease detection from retinal images (2023)](https://www.nature.com/articles/s41586-023-06555-x) | A domain-specific representation-learning comparison | Disease detection is not lesion segmentation; audit pretraining overlap and the selected OCT weights |

Start with the first paper after learning CAM, and return to the others during method design. The structural/text-guided paper's use of layer segmentations makes supervision provenance a concrete reading question. RETFound is an optional backbone comparison, not a required replacement for DINOv2. [RETFound author repository](https://github.com/rmaphoh/RETFound)

Do not assume natural-image WSSS rankings transfer to OCT. Lesions can be small, multiple, low contrast, and strongly constrained by anatomy. A natural-image foreground prior may select an entire retina or a prominent boundary instead of the target lesion.

**12. Study normalization, PEFT and full adaptation as controlled experiments.**

Separate four operations: input scaling/standardization; internal LayerNorm; L2 normalization used for similarity; and any normalization inside SSL heads. They affect different tensors and answer different questions.

In our input pipeline, RGB values are divided by 255. The imagenet condition then subtracts a channel mean and divides by a channel standard deviation. The unit condition omits that second step. During adaptation, the chosen transformation is applied after augmentation and before both teacher and student. Trace preprocessing.py and augmentations.py yourself. A pretrained model expects a particular input distribution; deviations are ablations, not automatically improvements.

For PEFT, understand it as a family of parameter-efficient adaptation methods, not a new pretraining objective. Read [LoRA](https://arxiv.org/abs/2106.09685), [Microsoft's implementation](https://github.com/microsoft/LoRA), and [Hugging Face PEFT's LoRA reference](https://huggingface.co/docs/peft/package_reference/lora). The PyTorch package is a learning/reference resource; our current native MLX adapters are implemented locally.

Write W'=W+(alpha/r)BA. If W has shape d_out by d_in, A has shape r by d_in, B has shape d_out by r, and BA has the same shape as W. r is the chosen adapter rank; alpha/r is its scaling. Count r(d_in+d_out) trainable adapter parameters, rather than d_in*d_out for the original matrix. Learn initialization, frozen weights, gradients through frozen operations, target projections, merging, checkpoint provenance and rank selection.

In our implementation LoRA targets query/value projections in all 12 blocks. At r=8 and dimension 384, the backbone adapter count is 12*2*8*(384+384)=147,456. This excludes the temporary SSL heads. Full backbone adaptation exposes 22,056,576 backbone parameters in the current implementation. Verify these numbers from saved reports instead of treating them as universal DINO counts.

Implement a tiny LoRA layer, verify the frozen base does not change, and compare merged versus unmerged output within a justified numerical tolerance. Explain why trainable parameter reduction does not imply the same reduction in activation memory or compute. In teacher/student LoRA, EMA of factors differs from EMA of their matrix product; understand our recorded factor-EMA policy.

For the eventual experiment compare frozen, LoRA and full adaptation with a fixed downstream segmentation procedure. Cross them with input conditions only if the research question justifies the extra runs. Match patient splits, preprocessing, seeds, sampling and update budgets; report compute as well. A one-step smoke run verifies plumbing and cannot demonstrate adaptation quality.

Checkpoint: defend the objective, target modules, rank, normalization, baseline and evaluation protocol. “LoRA is cheaper” alone is not a research contribution.

**13. Keep optional branches optional.**

| Branch | Resource | When it becomes useful |
|---|---|---|
| Swin | [Paper](https://arxiv.org/abs/2103.14030), [official implementation](https://github.com/microsoft/Swin-Transformer) | A deliberate hierarchical/multiscale backbone comparison; learn windows, shifts, attention masks, patch merging and relative positions |
| Spectral grouping | [TokenCut author repository and paper links](https://github.com/YangtaoWANG95/TokenCut) | A feature-affinity grouping baseline; learn eigenvectors, graph Laplacians and normalized cuts first |
| Retinal pretraining | [RETFound](https://github.com/rmaphoh/RETFound) | Compare generic versus retinal representations under the same downstream protocol |
| Prompted segmentation | [MedSAM](https://github.com/bowang-lab/MedSAM) | Only after specifying where prompts come from and accounting for external mask supervision |

You do not have to build Swin from scratch to make this research serious. A maintained reference implementation exists. A small educational implementation of window attention is useful; production reimplementation is justified only by a clear method/framework need. Swin and DINOv2 are not automatically successive stages: standard DINOv2 uses a ViT backbone, while Swin is another architecture. Swapping them changes the experiment.

TokenCut-style groups have no inherent disease names. A foreground partition might be anatomy rather than pathology. MedSAM does not turn image diagnoses into reliable prompts for free. These limitations are reasons to design comparisons carefully, not reasons to discard the approaches.

**14. Learn evaluation before claiming precision.**

Read [Metrics Reloaded](https://doi.org/10.1038/s41592-023-02151-z). Select measures based on lesion size, empty cases, boundary importance and clinical task, rather than adopting one leaderboard number.

For binary masks, Dice=2TP/(2TP+FP+FN), and IoU=TP/(TP+FP+FN). TP, FP and FN count true-positive, false-positive and false-negative pixels. Work out both on a 4-by-4 toy example. Show why an all-background prediction can have high pixel accuracy when lesions are rare. Do not use image-classification accuracy to claim pixel-level success.

Study per-class overlap, lesion sensitivity, false-positive lesion burden, boundary distance and spacing units, normal-image behavior, confidence calibration when probabilities are meaningful, and aggregation choices. Define how empty reference/predicted masks are handled. Boundary metrics require explicit conventions and valid spatial scale.

Use patient-disjoint splits wherever patient identifiers can be established. Keep adjacent slices/volumes together. Check duplicates and leakage from pretraining, threshold selection and external datasets. When several scans come from one patient, confidence intervals and resampling should respect that grouping. Define the sampling unit before reporting uncertainty.

Training with image labels can coexist with evaluation using independently annotated pixel masks. If masks guide architecture, hyperparameters or thresholds, those masks are validation supervision and must be disclosed; a separate untouched test set is still required. If absolutely no spatial reference is available, report qualitative/proxy evidence and its limitations rather than a measured claim of precise lesion segmentation.

Keep adaptation, localization and final-mask quality separate. Evaluate pseudo-masks as well as final predictions when evaluation annotations permit it: this reveals whether failure came from the features, seeds, propagation or decoder.

Use multiple prespecified seeds and matched comparisons when feasible. Record training time, extraction time, memory, resolution and trainable parameters. A confident claim requires repeatable improvements and failure analysis, not a selected attractive example.

**15. Turn reading into research competence.**

For every core paper, use three passes. First: title, abstract, figures, conclusions and limitations to establish relevance. Second: annotate inputs, supervision, losses, data splits and baselines. Third: work through the equations and trace the corresponding implementation. Reproduce a small component before attempting a complete training recipe.

Maintain a one-page card per paper:

    Citation/version and links:
    Exact prediction target:
    Training labels and external supervision:
    Input/output shapes:
    Central mechanism in my own words:
    Every loss term and its targets:
    Where gradients flow:
    Data/patient split and possible overlap:
    Metrics, aggregation and threshold selection:
    Ablation that supports the main claim:
    What is measured versus merely illustrated:
    Likely failure in our OCT setting:
    One small experiment I can implement:
    Unanswered questions:

For every equation, plug in a tiny numerical example. For every code block, predict shapes and outputs before running it. For every claimed gain, identify the baseline and information budget. Use AI to question and check your explanation, not to replace understanding the paper.

Suggested weekly routine for 12–15 hours: 3–4 hours concepts/video, 3 hours written mathematics, 4–5 hours implementation, 2 hours paper notes and experiment review. Leave a short explanation in your own words after each session. A useful weekly supervisor update has one finding, one figure/table, one failure or uncertainty, and one next experiment.

**16. Your first seven study days.**

| Day | Work | What you should finish |
|---|---|---|
| 1 | Read the task specification and AAO introduction; list uncertain target definitions | One-page research question and supervision inventory |
| 2 | Watch introductory vectors/span/matrices lessons | Five hand calculations with written shapes |
| 3 | Load a real scan and its saved patch array | A notebook showing original, crop and patch numbering |
| 4 | Study dot products, norms and cosine | Reproduce one dashboard similarity map numerically |
| 5 | Learn derivatives and one chain-rule example | Hand gradient and numerical finite-difference check |
| 6 | Watch a basic neural-network/backprop lesson; inspect a tiny training loop | Explain parameters, logits, loss and optimizer step |
| 7 | Revisit the research question and current feature pipeline | A five-minute explanation without slides or copied prose |

Do not start with a full DINOv2 pretraining implementation. Do not launch full-dataset adaptation merely to feel progress. Small calculations, saved-array inspection, data checks and a controlled baseline build the understanding needed to justify expensive experiments.

**17. A research experiment sequence after the foundations.**

1. Agree on the lesion ontology and spatial evaluation protocol; audit the actual dataset.
2. Freeze the existing pretrained baseline and reproduce features/crop coordinates/cache behavior.
3. Inspect normal/abnormal/irrelevant-image controls; keep a failure gallery without treating visual appearance as accuracy.
4. Establish one image-label-grounded localization baseline, such as a clearly specified MIL/CAM-style approach. State all assumptions.
5. Establish pseudo-mask generation and a simple decoder/refinement baseline before introducing multiple architectural changes.
6. Compare affinity refinement or consistency against that fixed baseline. Record failure at boundaries and small lesions.
7. Compare frozen, self-supervised LoRA-adapted and fully adapted features with the same downstream method and splits.
8. Evaluate the input-normalization hypothesis with matched conditions; do not choose the winner by heatmap appearance.
9. Test one specific proposed contribution. Possible questions include whether anatomical constraints reduce leakage or whether adapter placement improves small-lesion localization at a fixed budget. These are hypotheses, not novelty claims.
10. Review relevant recent literature again, verify external data/pretraining overlap, run prespecified repeated experiments and publish reproducible configuration/evaluation details.

The central competency is being able to follow the entire chain: what information was observed, what the loss encourages, how a pixel-level prediction is produced, and what evidence could show that it is correct. Learning an architecture name is only one small part of that chain.
