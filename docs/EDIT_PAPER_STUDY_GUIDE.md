# EDIT: a complete study companion for the OCT project

Source: Wenfeng Feng and colleagues, *EDIT: Enhancing Vision Transformers by Mitigating Attention Sink through an Encoder-Decoder Architecture*, [arXiv:2504.06738v2](https://arxiv.org/pdf/2504.06738v2), revised 16 October 2025. Read against v2: earlier versions can differ. The source is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); this is an independently written, adapted explanation with worked examples and critical commentary, not the authors' text or an endorsed implementation.

This companion covers the abstract, Sections 1–5, all five numbered equations, all five figures, all five tables, and the purpose of all 45 bibliography entries. The 16-page PDF has no separate appendix. Some implementation details are not specified by the paper; they are identified rather than invented. Numerical examples outside the results tables are teaching examples, not measured OCT results. The proposed OCT experiments are our proposals, not claims made or tested by EDIT.

## 1. The exact question the paper answers

An ordinary Vision Transformer usually processes image patch tokens and one classification token, CLS, together. CLS is a learned vector that becomes a whole-image summary. The authors observe unusually large incoming attention to CLS in pretrained DeiT3 models. They argue that using one joint token sequence for local feature processing and global aggregation interferes with useful patch relationships.

EDIT separates these jobs. A patch-only encoder updates image representations. A separate CLS decoder reads each successive encoder layer through cross-attention. Decoder parameters are reused across depth. The model is trained for image classification and evaluated on classification transfer and supervised semantic segmentation.

The OCT question is different: given an OCT image and its disease label, infer which pixels belong to pathological regions without training masks. EDIT may inform the representation or aggregation architecture; it supplies neither an OCT lesion definition nor a complete image-label-supervised segmentation algorithm.

Three distinctions govern this reading:

- A dense feature is a vector associated with a spatial location; its channels do not automatically name tissues or diseases.
- An attention weight is a routing coefficient inside a network; it is not automatically a lesion probability.
- Accurate image classification needs sufficient evidence somewhere; accurate segmentation needs the correct spatial extent everywhere.

## 2. Start with the objects being manipulated

Write an image as X in R^(H×W×C). R means real numbers; H is height, W width, C channels. RGB has C=3. For a grayscale OCT image replicated into RGB, the channels initially contain the same intensity information. This satisfies the pretrained input format but does not create three independent measurements.

With non-overlapping p×p patches, assuming H and W are divisible by p, the number of patches is N=(H/p)(W/p). Flatten a patch into p²C numbers. Multiply by a learned matrix W_E of shape (p²C)×D, add a bias and positional embedding, and obtain a D-dimensional token:

    t_i = flatten(patch_i) W_E + b_E + position_i.

Here i indexes a patch. A matrix multiplication forms weighted sums. If a three-number toy patch is [2,1,3] and one column of W_E is [0.5,2,-1], that output coordinate is 2×0.5+1×2+3×(-1)=0. The actual embedding has D such weighted sums.

Positions tell the otherwise permutation-equivariant token-processing operation where patches came from. They do not provide lesion labels. As layers progress, a patch's vector incorporates context from other locations; it remains associated with its original grid position but no longer describes only its original pixels.

For the project's default DINOv2 ViT-S/14, 224/14=16, so N=16×16=256 and D=384. Per image the patch features have shape [256,384], spatially [16,16,384]. With batch B the shape is [B,256,384]. Adding CLS gives [B,257,384]. This assumes the project's non-register checkpoint. EDIT's patch-16 comparisons at 224 instead have 14×14=196 patches. Never mix these counts.

One float32 DINOv2 patch array contains 256×384=98,304 numbers, requiring 393,216 bytes before compression and metadata. A visual heatmap is a projection or statistic of these numbers, not the complete dense representation.

An analogy: 256 field researchers each maintain a 384-number notebook. Patch processing lets researchers exchange information. CLS is the editor writing the article's overall summary. EDIT lets researchers collaborate without reading the editor's evolving summary; the editor can still read their updated notebooks at every stage.

## 3. Attention, from individual arithmetic to tensors

The same token is projected into query Q, key K, and value V roles. Query describes what information the current token seeks; key describes what a candidate token offers; value contains information to mix. These are learned numerical roles, not literal English questions or semantic labels.

With row-vector convention and a token matrix Z of shape T×D:

    Q = Z W_Q; K = Z W_K; V = Z W_V.

For one head, Q and K have T rows and d coordinates. QK^T has shape T×T: entry (i,j) is the dot product of query i with key j. Superscript T transposes rows and columns. Dividing by sqrt(d) prevents typical dot-product magnitude from growing simply because the number of terms grew. Under independent zero-mean unit-variance coordinates, a sum of d products has variance d; scaling by sqrt(d) makes that variance order one. Real learned coordinates need not satisfy those assumptions exactly.

Equation (3) in the paper is the basic attention operation:

    A = softmax(QK^T / sqrt(d)); output = AV.

Softmax is applied across candidate keys separately for each query row. If a row of scores is s, then A_j=exp(s_j)/sum_k exp(s_k). The output row is a weighted sum of value rows. Each row of A sums to one before attention dropout. The weights are nonnegative. A is generally not symmetric: token i can attend strongly to j without j attending strongly to i.

In a fully worked two-key example, q=[1,0], k1=[1,0], k2=[0,1], and d=2. Dot products are 1 and 0. Scaled scores are 1/sqrt(2)=0.7071 and 0. Their exponentials are approximately 2.0281 and 1, with total 3.0281. The weights are approximately 0.6698 and 0.3302. If v1=[2,0] and v2=[0,4], the output is 0.6698[2,0]+0.3302[0,4]=[1.3396,1.3208]. This output vector, not the weight vector, is passed onward.

For multi-head attention, different projections make several such calculations. If D=384 and there are six equal-sized heads, each head uses d=64. Each output has 64 channels; concatenating six restores 384 channels; an output projection W_O mixes them. The paper's compact Equation (3) omits the explicit concatenation and output projection. Six heads need not correspond to six named anatomical structures, and a head's role can vary with image and depth.

Equation (4), cross-attention, has the same arithmetic but different sources: Q comes from one sequence, K and V from another. In general Q is Nq×d and K is Nk×d, giving an Nq×Nk attention matrix. They need not have equal sequence lengths. EDIT uses one CLS query and N patch keys, so its decoder attention map has shape 1×N per image, not N×N.

Figure 2 illustrates this source distinction. In its self-attention panel all three projections originate from the same sequence. In the cross-attention panel the query sequence is separate from the sequence supplying keys and values. The diagram is about information sources; it does not imply that cross-attention uses a fundamentally different similarity formula.

## 4. All the remaining equations: normalization, residuals, FFN

Let z_(i-1) be the token sequence entering transformer layer i. The subscript is layer index, not a derivative or power. The paper's Equations (1) and (2) are:

    a_(i-1) = MSA(LN(z_(i-1))) + z_(i-1)
    z_i     = FFN(LN(a_(i-1))) + a_(i-1).

MSA is multi-head self-attention. LN is LayerNorm. FFN is a feed-forward network. The + signs are elementwise residual additions: a layer learns a correction while preserving a direct path for its input. If input is [2,-1] and the branch predicts [0.2,0.3], the residual result is [2.2,-0.7]. This is not concatenation.

LayerNorm normalizes channels within each token, using learned scale gamma and shift beta:

    mu = (1/D) sum_j z_j
    variance = (1/D) sum_j (z_j-mu)^2
    LN(z)_j = gamma_j (z_j-mu)/sqrt(variance+epsilon) + beta_j.

Epsilon is a small positive number preventing division by zero. For [1,2,3], mu=2 and variance=(1+0+1)/3=2/3. Ignoring epsilon and choosing gamma=1, beta=0 gives approximately [-1.225,0,1.225]. The actual network learns gamma and beta. LayerNorm is not the same as image normalization, which scales RGB intensities before tokenization, or L2 normalization, which scales a feature vector to unit Euclidean length for cosine similarity.

Equation (5) is FFN(a)=W2 sigma(W1 a), using column-vector convention. With row-vector convention the matrices appear on the other side; the operation is the same. W1 maps each token to a hidden space; sigma is a nonlinear activation; W2 maps back. Biases are omitted in the paper's notation. A typical ViT uses GELU and an expanded hidden dimension, but omitted settings should be checked against the actual implementation rather than inferred solely from this equation. GELU can be written x Phi(x), where Phi is the standard normal cumulative distribution function. At x=1 its value is about 0.8413.

Attention mixes information between token positions. The ordinary FFN transforms each token independently using shared weights. Their combination gives contextual exchange followed by richer channel processing. The paper's encoder uses pre-normalization: LN before each branch, residual after it. Figure 3 draws the decoder as cross-attention, residual addition, then LN: this is a different placement and matters when reproducing the architecture.

## 5. What is an attention sink, precisely?

Partition ordinary ViT attention by who queries and who supplies a key:

    A = [ CLS→CLS      CLS→patches ]
        [ patches→CLS  patches→patches ].

Here an arrow means the query attends to the destination key/value. Information from that destination contributes back to the query's output. CLS→patches aggregates patch values into a global summary. Patches→CLS lets patches read the global-summary value. These directions must not be interchanged when interpreting a dashboard.

The authors hypothesize that the bottom-left block can attract excessive probability mass, reducing the mass left for patch-to-patch interaction. Their Figure 1 examines 12 layers of pretrained DeiT3 Small and Base models, using the named Hugging Face checkpoints deit3_small_patch16_224.fb_in1k and deit3_base_patch16_224.fb_in1k. The CLS incoming-attention statistic exceeds the average input-token statistic by more than an order of magnitude in their plots. Panel (a) uses a logarithmic vertical scale. Panel (b) displays the leading 16×16 submatrix of each 197×197 attention matrix for the Small model. That 16×16 is a cropped query/key matrix, not a 16×16 spatial image grid; the full patch-16 image grid here is 14×14. This differs from our DINOv2 patch-14 model's actual 16×16 spatial grid.

However, plotted values above one cannot be single row-softmax probabilities. The paper does not specify the complete aggregation and sample-count protocol for that figure. A sum of incoming weights over queries can exceed one. We should not invent its exact reduction or confuse incoming attention with the outgoing CLS attention used for heatmaps.

Here is a controlled teaching example. Four patch-key scores are [2,1,0,0], while the CLS-key score is adjustable c. The patch exponential total is e²+e+1+1≈12.1073. CLS receives e^c/(12.1073+e^c).

| CLS score c | CLS weight | Total weight to all four patches |
|---:|---:|---:|
| 0 | 7.63% | 92.37% |
| 2 | 37.90% | 62.10% |
| 4 | 81.85% | 18.15% |

Raising the CLS score changes the common denominator and suppresses all patch weights even when their relative scores stay unchanged. Removing CLS from this single calculation renormalizes patches to approximately [61.03%,22.45%,8.26%,8.26%].

Softmax itself does not prefer CLS: equal logits give equal probabilities regardless of their common value, including negative values. The learned logits, training dynamics and architecture determine a sink. Also, a large attention coefficient does not prove harmful information flow: V, output projection, residuals and later layers affect the outcome. High attention and causal harm are different hypotheses.

Another useful arithmetic check: if all patch queries allocate mass s to CLS and spread the remainder uniformly across N patches, CLS receives R=N*s/(1-s) times the incoming attention of an average patch. Solving gives s=R/(N+R). With N=196, R=10 implies s≈4.85%, not 90%. With N=256 it implies 3.76%. A single token can receive many times the average token's attention while most total attention still goes to patches. This calculation is a toy aggregation model, not a reconstruction of Figure 1.

Post-hoc hiding the CLS column in a visualization does not change the computation. Renormalizing the remaining values makes a conditional distribution over patches. Masking CLS during inference changes computation but leaves weights trained under the original architecture. Retraining a genuinely separate encoder-decoder is a third, substantially different intervention.

## 6. EDIT, layer by layer

Section 3 proposes an aligned pair of streams. Let P_l denote N patch vectors after encoder layer l; c_l denotes the one CLS state after decoder step l. The following recurrence is our notation for Figure 3, not an additional numbered equation from the paper:

    P_l = Encoder_l(P_(l-1))
    delta_l = CrossAttention_shared(Q=c_(l-1), K=P_l, V=P_l)
    c_l = LN(c_(l-1) + delta_l).

Q, K and V in that recurrence indicate their source vectors; learned projections still occur. The decoder reads the current encoder output and the previous decoder state. It is not a parallel computation independent of the current encoder output. Each next encoder layer receives P_l; each next decoder step receives c_l.

The patch encoder retains ordinary multi-head self-attention and FFN residual blocks. Its input sequence contains patches and positional information, with no CLS token competing as an encoder key. The decoder uses a single cross-attention head. Figure 3 does not show a decoder FFN. The dashed boundary denotes parameter sharing among decoder stages: repeat one learned reading rule at different depths. Encoder layer weights are not stated to be shared. Nor are encoder and decoder weights identical.

The paper's symbol N is also used for layer count in its architecture description; avoid confusing that with its earlier patch count. Here L denotes total layers. The final c_L is passed to a linear classifier and softmax for image probabilities. The model is not an autoregressive text generator, and this CLS decoder is not itself a pixel-mask decoder.

Imagine reading a medical chart in rounds. At round 1 the editor reads local brightness/edge descriptions, at round 2 increasingly contextual descriptions, and later more semantic features. The editor updates its summary each round. This is an intuition, not a guarantee that a particular layer exclusively represents edges or diagnoses. Learned layers overlap in function.

Sharing the decoder saves parameters: if one decoder has P parameters and there are L steps, sharing uses P rather than L×P parameters. It still performs L computations. The paper reports higher FLOPs than DeiT3, not free acceleration.

Removing one token reduces encoder attention-score entries from (N+1)² to N², a reduction of 2N+1 per head. But the extra decoder requires projections and attention at every layer. Counting score entries alone is not a FLOP estimate for the entire model.

Separation is a forward-routing property, not gradient isolation. Classification loss propagates through the classifier, CLS state, cross-attention, and patch keys/values into the encoder. Patches can therefore learn features useful for the class objective even though they never read CLS during their forward updates.

An important research distinction: a decoder added to cached, frozen DINOv2 features cannot remove the original backbone's CLS interactions. It learns a new reader of the same features. A true EDIT-like encoder alteration changes the backbone graph and generally requires adaptation or retraining. Loading shape-compatible pretrained weights is not proof of functional equivalence.

## 7. Every dataset and training setting

Section 4.1 describes the authors' available RTX 3090/4090 resources, restricting their largest model to Base and ImageNet-21k pretraining to 224-pixel images. Its statement that these cards do not support cross-node distributed training should not be treated as a universal hardware prohibition; distributed training can communicate over network backends. The defensible reading is a limitation of their available setup.

ImageNet-1k has approximately 1.3 million images and 1,000 classes. The paper filters ImageNet-21k to remove classes with fewer than 500 images, retaining 11,582,723 images and 10,450 categories, and reserves 50 images per category for validation. Transfers use CIFAR-10, CIFAR-100, Flowers-102, DTD and Caltech-256. Segmentation uses ADE20K.

The paper describes ADE20K as 20k training/5k validation and more than 150 categories. That does not match the standard scene-parsing protocol: the original [ADE20K paper](https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhou_Scene_Parsing_Through_CVPR_2017_paper.pdf) gives 20,210 training and 2,000 validation images; the usual benchmark evaluates 150 semantic classes. Treat EDIT's dataset sentence as an error or an undocumented split, not a reproducible alternative split specification.

Table 1, transcribed from the rendered PDF:

| EDIT variant | Embedding dimension | Encoder attention heads | Parameters | FLOPs |
|---|---:|---:|---:|---:|
| Tiny | 192 | 3 | 5.82M | 1.42G |
| Small | 384 | 6 | 22.30M | 5.28G |
| Base | 768 | 12 | 87.76M | 20.27G |

The decoder is single-head regardless of the encoder head count. Small and Base use DeiT3 configurations; Tiny derives from DeiT-Tiny because the authors say a DeiT3-Tiny configuration was unavailable. Later tables nevertheless label a baseline DeiT3-T: check the exact recipe if reproducing that comparison.

Table 2, all reported settings (disabled means the paper prints a cross):

| Setting | ImageNet-21k pretraining | ImageNet-1k pretraining | Transfer |
|---|---|---|---|
| Epochs | 240 | 800 | 400 |
| Batch size | 2048 | 2048 | 768 |
| Optimizer | LAMB | LAMB | LAMB |
| Learning rate | 0.003 | 0.003 | 0.0001 |
| LR schedule | Cosine | Cosine | Cosine |
| Weight decay | 0.02 | 0.02 | 0.01 |
| Warmup epochs | 5 | 5 | 5 |
| Label smoothing epsilon | 0.1 | Disabled | 0.1 |
| Stochastic depth | 0.05 | 0.05 | 0.1 |
| Repeated augmentation | Disabled | Enabled | Disabled |
| Gradient clipping | 1.0 | 1.0 | Disabled |
| Horizontal flip | Enabled | Enabled | Disabled |
| Random resized crop | Disabled | Enabled | Disabled |
| 3 Augment | Enabled | Enabled | Enabled |
| LayerScale | Enabled | Enabled | Enabled |
| Mixup alpha | Disabled | 0.8 | Disabled |
| CutMix alpha | 1.0 | 1.0 | 1.0 |
| Color jitter | 0.3 | 0.3 | Disabled |
| Evaluation crop ratio | 1.0 | 1.0 | 1.0 |
| Loss | Cross-entropy | Binary cross-entropy | Cross-entropy |

An epoch is a pass through the training data; batch size is the number of samples contributing to an update (check effective size when accumulating). Gradient accumulation computes gradients over several smaller microbatches before updating, helping memory. It is not universally identical under all random augmentation and numerical settings.

LAMB is an adaptive optimizer with layer-wise trust-ratio scaling for large-batch training. Learning rate controls update magnitude. Weight decay discourages large weights. Warmup gradually raises the learning rate initially; a cosine schedule reduces it along a smooth cosine curve thereafter. Gradient clipping limits gradient norm to avoid extreme updates. These choices are part of the training recipe, not architectural consequences of EDIT.

Label smoothing replaces a hard one-hot target with a distribution having some mass on other classes; under a common convention y'=(1-epsilon)y+epsilon/K. Stochastic depth randomly drops residual branches during training. LayerScale learns multiplicative channel scales on residual branches. Repeated augmentation presents differently transformed versions of an image. Random resized crop selects and rescales a subregion. Horizontal flipping reverses the image left/right. Color jitter changes brightness/contrast/color statistics. The named 3 Augment recipe comes from the DeiT3 training setup; the EDIT table alone is insufficient to reconstruct all implementation probabilities.

Mixup forms a convex mixture of two images and labels. CutMix replaces a region with content from another image and mixes label targets according to area. Alpha parameterizes their random mixing distribution; it is not itself the fraction mixed. These assumptions can be problematic for OCT if a crop removes all pathological tissue while retaining the disease label, or if region replacement creates anatomically implausible boundaries. The paper does not validate its augmentations for OCT.

Cross-entropy for a class y is -log p_y: predicted probability 0.8 gives loss about 0.223, probability 0.1 gives 2.303. Binary cross-entropy sums class-wise terms -[y log p+(1-y)log(1-p)], generally using sigmoid scores. Reporting BCE for ImageNet-1k does not make that experiment a normal/abnormal binary task: BCE can operate across many class indicators and mixed targets. The paper does not fully specify every target-processing detail.

Additional text adjustments: Tiny stochastic depth is reduced to zero; only Small/Base and corresponding DeiT3 models are trained on ImageNet-21k for 240 epochs; Base uses timm gradient accumulation. A prose sentence reports a change from 83.8 to 83.7 accuracy, while the tabulated DeiT3-Base value is 83.6. Preserve the distinction rather than silently harmonizing numbers.

These are expensive large-scale supervised training schedules. CPU feature extraction on a few OCT images does not reproduce them. Our earlier teacher–student adaptation is a separate self-supervised method and should not be presented as EDIT's training objective.

## 8. Table 3 and Figure 4: what improves, and at what cost?

Table 3(a), regular ImageNet-1k training; accuracy is top-1 percentage. A dash means unreported, not zero. ViT/DeiT values are taken from prior work while DeiT3 is reproduced by the authors, so not every row is a controlled single-factor comparison.

| Model | Input side | Parameters | FLOPs | Top-1 |
|---|---:|---:|---:|---:|
| ViT-B/16 | 384 | 86M | 55.4G | 77.9 |
| ViT-L/16 | 384 | 307M | 190.7G | 76.5 |
| DeiT-T | 224 | 5M | 1.1G | 72.2 |
| DeiT-S | 224 | 22M | 4.3G | 79.8 |
| DeiT-B | 224 | 86M | 16.9G | 81.8 |
| DeiT3-T | 224 | 6M | 1.3G | 73.6 |
| DeiT3-S | 224 | 22M | 4.6G | 81.3 |
| DeiT3-S | 384 | — | — | — |
| DeiT3-B | 224 | 87M | 17.6G | 83.6 |
| DeiT3-B | 384 | — | — | — |
| EDIT-T | 224 | 6M | 1.4G | 75.5 |
| EDIT-S | 224 | 22M | 5.3G | 81.8 |
| EDIT-S | 384 | — | — | — |
| EDIT-B | 224 | 88M | 20.3G | 83.7 |
| EDIT-B | 384 | — | — | — |

Table 3(b), ImageNet-21k pretraining then ImageNet-1k evaluation after fine-tuning:

| Model | Input side | Parameters | FLOPs | Top-1 |
|---|---:|---:|---:|---:|
| ViT-B/16 | 384 | 86M | 55.4G | 84.0 |
| ViT-L/16 | 384 | 307M | 190.7G | 85.4 |
| DeiT-T | 224 | — | — | — |
| DeiT-S | 224 | — | — | — |
| DeiT-B | 224 | — | — | — |
| DeiT3-T | 224 | — | — | — |
| DeiT3-S | 224 | 22M | 4.6G | 83.1 |
| DeiT3-S | 384 | 22M | 12.5G | 84.6 |
| DeiT3-B | 224 | 87M | 17.6G | 85.1 |
| DeiT3-B | 384 | 87M | 49.4G | 86.1 |
| EDIT-T | 224 | — | — | — |
| EDIT-S | 224 | 22M | 5.3G | 83.5 |
| EDIT-S | 384 | 22M | 14.5G | 84.8 |
| EDIT-B | 224 | 88M | 20.3G | 85.4 |
| EDIT-B | 384 | 88M | 57.5G | 86.3 |

Top-1 measures whether the single highest-scoring class is correct. 81.8−81.3=0.5 percentage points, distinct from a 0.5% relative gain. The ImageNet-1k improvements over paired DeiT3 rows are +1.9, +0.5, +0.1 points for Tiny, Small, Base. At 224 after ImageNet-21k pretraining, the improvements are +0.4 for Small and +0.3 for Base; at 384 both are +0.2. Hence the prose claim that the gain grows from Small to Base on the larger dataset is not supported by those tabulated differences.

Figure 4 is a plot of accuracy versus parameter count with an inset relating selected ImageNet-21k-pretrained EDIT configurations to FLOPs. It illustrates scale/compute tradeoffs; it is not a new independent experiment. The text discusses underfitting when capacity is too small and overfitting when capacity is too large relative to data. These are useful hypotheses, but a handful of configurations does not establish a general scaling law or diagnose those mechanisms without learning curves and controlled studies.

The authors describe parameter overheads of about 2%, 1%, 1%, and FLOP overheads about 12%, 14%, 15%, for Tiny/Small/Base. Rounded table entries do not reproduce all percentages exactly. FLOPs count operations; they do not directly measure latency, memory or energy. Although the caption says throughput, the table does not report images/second. No seed spread or confidence intervals are provided to establish whether the smallest accuracy differences are robust.

## 9. Figure 5: interpretability and the extent problem

The paper shows 12 successive attention maps for two natural images. For the dessert, the authors describe initial focus on plate/sauce boundaries, followed by focus on central chocolate and cream. For the kitten, they describe broader context and silhouette followed by attention to face and eyes. These are decoder readout maps over patches, illustrating sequential aggregation.

A crucial counterexample for our project: a model can recognize a cat from its eyes while leaving most of its body unhighlighted. Likewise, recognizing a diseased OCT scan from one characteristic abnormality does not locate the entire pathological area. A narrower heatmap can improve classification while reducing segmentation recall.

Qualitative maps show a pattern, not guaranteed causal explanation. They do not establish full-object overlap, robustness across cases, or accurate clinical boundaries. Two selected examples do not quantify a dataset-level effect. The paper does not give a complete quantitative explanation-faithfulness evaluation or a threshold-selection protocol for masks.

A simple toy calculation illustrates the gap. Suppose a true abnormal region has 16 patches. A threshold selects four of them and no other patch: precision=4/4=1, recall=4/16=0.25, and IoU=4/(4+0+12)=0.25. Classification can still be perfect if those four patches are sufficient evidence. Conversely, selecting every patch increases coverage but creates many false positives. Threshold choice cannot magically resolve ambiguous evidence.

For pixel predictions, TP counts correctly predicted lesion pixels, FP incorrectly predicted lesion pixels, and FN missed lesion pixels. IoU=TP/(TP+FP+FN). Dice=2TP/(2TP+FP+FN). These require a reference mask. Image labels alone cannot supply those counts.

## 10. Tables 4 and 5: transfer and segmentation

Table 4, all numbers are classification accuracy percentages. The printed table labels its first two columns CIFAR-100. The first is interpreted here as CIFAR-10 from the dataset list and values; this is a clearly marked correction, not the literal printed header.

| Model | CIFAR-10 (inferred header) | CIFAR-100 | Flowers-102 | DTD | Caltech-256 |
|---|---:|---:|---:|---:|---:|
| ViT-B/16 | 98.1 | 87.1 | 89.5 | — | — |
| DeiT-B | 99.1 | 90.8 | 98.4 | — | — |
| DeiT3-B | 99.3 | 92.5 | 98.6 | 81.5 | 94.1 |
| EDIT-B | 99.3 | 93.0 | 98.9 | 81.4 | 94.2 |

EDIT ties on CIFAR-10, improves CIFAR-100 by 0.5 points, Flowers by 0.3, Caltech by 0.1, and is lower on DTD by 0.1. The prose says it outperforms on all tasks; the actual table does not. Transfer models here are ImageNet-1k pretrained at 224, not automatically the strongest ImageNet-21k variants.

For segmentation, the authors use the Segmenter Mask Transformer setup for 64 epochs. [Segmenter](https://arxiv.org/abs/2105.05633) turns patch features into class masks through a segmentation decoder. This is supervised semantic segmentation on a dataset with pixel labels. The EDIT CLS decoder and the downstream Segmenter mask decoder are different components.

Table 5, mean intersection-over-union (mIoU) percentages:

| Segmentation method | Backbone | Parameters | Single-scale | Multi-scale |
|---|---|---:|---:|---:|
| Seg-T-Mask | ViT | 7M | 38.1 | 38.8 |
| Seg-S-Mask | ViT | 27M | 45.3 | 46.9 |
| Seg-B-Mask | ViT | 106M | 48.5 | 50.0 |
| Seg-B-Mask | DeiT | 87M | 47.1 | 48.1 |
| Seg-S-Mask | DeiT3 | 26M | 45.2 | 46.7 |
| Seg-B-Mask | DeiT3 | 103M | 49.0 | 50.8 |
| Seg-S-Mask | EDIT | 27M | 47.2 | 47.8 |
| Seg-B-Mask | EDIT | 105M | 49.9 | 51.5 |

For each semantic class, compute IoU from its TP/FP/FN, then average over evaluated classes to obtain mIoU. This differs from global pixel accuracy and from a single foreground lesion IoU. Single-scale uses one inference scale; multi-scale combines predictions from multiple image scales, costing additional inference compute. The exact scales and combination settings require the referenced implementation/protocol, not guesswork.

The matched Small improvements over DeiT3 are +2.0 single-scale and +1.1 multi-scale points. Base improvements are +0.9 and +0.7. The strongest value, 51.5, is an ADE20K multi-scale mIoU, not OCT lesion accuracy and not mask quality obtained from image labels alone. The paper does not fully document how the EDIT CLS branch is retained or discarded when attaching Segmenter; that is a reproduction detail to resolve.

## 11. Introduction, related work and every bibliography entry

The introduction positions transformers as alternatives to CNNs, highlights special tokens, and motivates splitting local representation and global aggregation. A technical nuance: convolution is translation equivariant under appropriate conditions, not automatically perfectly translation invariant after all boundary, stride and pooling operations.

Section 2 explains ViT blocks, use of special tokens, and encoder-decoder architectures. The purpose of the references is easier to understand in groups. The following map covers every reference number without pretending each cited paper was independently reproduced:

| Paper references | What they supply to EDIT's argument | Priority for our OCT project |
|---|---|---|
| 1 Attention Is All You Need | Transformer/self- and cross-attention foundations | High |
| 2 BERT | Bidirectional transformer and special-token precedent | Background |
| 3 original GPT; 4 GPT-3; 5 instruction-following/RLHF | Context on transformer development in language | Low for this specific experiment |
| 6 ViT | Patch embeddings and image classification with transformers | High |
| 7 ResNet; 8 LeViT | CNN/residual and hybrid efficient-vision context | Supporting |
| 9 StreamingLLM | Attention-sink phenomenon in language models | High for distinguishing mechanisms |
| 10 DeiT | Data-efficient vision training and distillation token | High |
| 11 AdaTape | Adaptive additional tokens | Background |
| 12 BEiT | Masked-image modeling/token precedent | Supporting |
| 13 DETR; 14 ViDT | Object queries and token roles for detection | Supporting |
| 15 Perceiver; 16 Perceiver IO | Latent query arrays and cross-attention for structured inputs/outputs | Supporting |
| 17 Memory Transformer; 18 Recurrent Memory Transformer; 19 learnable-memory fine-tuning | Memory tokens and persistent/reused information | Supporting |
| 20 Better Plain ViT Baselines | Pooling alternatives to CLS aggregation | High as a control |
| 21 CaiT, Going Deeper with Image Transformers | Prior class-attention separation | High for novelty assessment |
| 22 DINO | Self-supervised ViT features and emergent spatial structure | Essential for our backbone motivation |
| 23 When ViTs Outperform ResNets | Architecture/training choices beyond large pretraining | Supporting |
| 24 TOAST | Adaptation via attention steering | Supporting |
| 25 minimalistic white-box transformers/CRATE | Structure and segmentation emerging from another formulation | Optional follow-up |
| 26 SimPool | Alternative supervised pooling and spatial attention | Useful control |
| 27 BART; 28 T5; 29 UL2 | Encoder-decoder language-model context | Background; 29 is UL2, not simply another T5 paper |
| 30 Layer-wise Coordination for NMT | Earlier aligned encoder-decoder precedent | High for the architecture's lineage |
| 31 ImageNet; 32 ImageNet-21k Pretraining for the Masses | Pretraining data/protocol | High for reproducibility |
| 33 CIFAR; 34 Flowers; 35 DTD; 36 Caltech-256 | Transfer datasets | Consult when reproducing those rows |
| 37 ADE20K | Pixel-supervised segmentation benchmark | High |
| 38 DeiT III; 39 timm | Main architecture/training baseline and implementation library | Essential for reproduction |
| 40 Scaling Vision Transformers; 41 language-model scaling laws | Context for scale/capacity discussion | Supporting, not proof of EDIT's extrapolation |
| 42 Faithfulness of ViT Explanations; 43 Transformer Interpretability Beyond Attention Visualization; 44 Quantifying Attention Flow; 45 ViT Explainability Review | Why interpretation requires more than an attractive raw attention map | High |

The closest additional source for DINOv2 is [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588). It studies high-norm spatial tokens used for internal computation and supplies register tokens as an alternative. That is related to spatial artifacts but not identical to EDIT's incoming-CLS-attention observation. Registers can be useful computational workspace; removing special tokens is not universally beneficial. [CaiT](https://arxiv.org/abs/2103.17239) is especially important because class-attention separation predates EDIT; EDIT's specific layer alignment, recurrent shared decoder, and evaluation are the relevant combination to assess.

Section 5 concludes that this separation improves tested representation/classification behavior and suggests larger data and more applications. Those future directions remain proposals. It contains no OCT study, no LoRA experiment, no Swin implementation, and no weakly supervised mask-learning objective.

## 12. Alignment with the actual local project

The inspected project code uses DINOv2 dense features and single-image analysis. Relevant source files are:

| File | Connection to this paper |
|---|---|
| src/oct_dinov2_mlx/preprocessing.py | RGB conversion, shortest-side resize, center crop, image normalization; distinct from transformer LN |
| src/oct_dinov2_mlx/inspection.py | Extracts final patch features and an explicitly selected layer's full attention; computes cosine/Pearson descriptor similarities |
| src/oct_dinov2_mlx/dashboard.py | Displays inspection results; visualization is diagnostic, not segmentation ground truth |
| src/oct_dinov2_mlx/backbone.py | MLX DINOv2 backbone; would be affected by a real encoder-graph modification |
| src/oct_dinov2_mlx/pretrained.py | Pretrained extraction path used for the baseline |
| src/oct_dinov2_mlx/adaptation.py | Existing adaptation machinery; its objective is separate from EDIT's supervised training recipe |

The current inspection function validates six heads of 257×257 attention for one chosen layer. It saves arrays under names including imagenet_attention, unit_attention, imagenet_patches, imagenet_cosine and imagenet_pearson, with a matching JSON report. Here imagenet/unit indicate input normalization, not different datasets. Features are final-layer output even when attention is requested from an earlier layer, so do not present them as features from that earlier layer.

With the stored attention A[head,query,key] and CLS at index zero:

    A[:, 0, 1:]    # CLS queries patch keys: global readout over patches
    A[:, 1:, 0]    # patch queries CLS key: incoming-to-CLS statistic of interest
    A[:, 1:, 1:]   # patch-to-patch routing

The last block's rows need not sum to one: omitted mass may go to CLS. Renormalize only if explicitly reporting conditional attention over patches. Averaging heads may conceal a head-specific sink. Saving every layer is necessary for a genuine layer-by-layer plot; the present inspection output stores a selected layer per invocation, not automatically all layers in one array.

Cosine between feature vectors f_i and f_j is (f_i dot f_j)/(norm(f_i) norm(f_j)). Pearson correlation subtracts each vector's coordinate mean before the same normalized dot product. These compare learned descriptors across channels. They are symmetric; attention generally is not. Neither statistic proves that two patches share a pathology label or that one causally affects another.

Input normalization currently occurs in normalize_rgb: first divide by 255, then use ImageNet mean (0.485,0.456,0.406) and standard deviation (0.229,0.224,0.225), unless unit mode is selected. Unit mode still scales to [0,1]; it is not raw [0,255]. This normalization does not mathematically remove CLS competition. Keep it fixed in architectural comparisons, and study it as a separate ablation.

The present resize-to-shortest-side-256 then 224 center crop can omit peripheral anatomy. For a segmentation study we must retain coordinate transforms, inspect lesion coverage, and use a deliberate geometry protocol. Upsampling 16×16 features to 224×224 does not create measurements of a true lesion boundary inside each original 14×14 patch. Higher-resolution or multi-scale experiments need correct positional interpolation and substantially more computation.

No pipeline changes or new model-performance claims are made by this study guide. A repository implementation with DINOv2 initialization and OCT adaptation would be an EDIT-inspired experiment unless the paper's architecture, optimization and evaluation are reproduced closely enough to justify a stronger claim.

## 13. A defensible OCT research plan suggested by the paper

First define the target with the professor: which physical finding should a mask represent for each disease label? A diagnosis category need not correspond to one unique contiguous lesion. Distinguish fluid, structural abnormality and other findings rather than pretending an image label supplies a pixel ontology.

Separate training supervision from evaluation evidence. Training can use only disease labels, but a claim of precise lesion segmentation still requires held-out reference masks or a clearly described independent expert evaluation. A small pixel-annotated validation/test cohort is compatible with weak training supervision if masks are not used to train the segmentation model. Any mask-informed hyperparameter selection must be disclosed; tuning on final test masks is leakage. If no masks exist anywhere, report localization proxies and qualitative findings, not a measured Dice or precise-boundary claim.

Suggested stages, each with one falsifiable question:

1. **Audit the frozen baseline.** Across predefined patient-separated normal/disease images, all layers and all heads, quantify patch→CLS mass, attention entropy, descriptor norms and spatial artifacts. Include blank, random-noise and unrelated-image controls. Question: does the specific DeiT3 observation occur in our DINOv2 checkpoint on OCT?
2. **Keep different interventions separate.** Compare the original backbone; a new external query head on frozen features; an inference-only CLS-mask diagnostic; and, if warranted, a retrained EDIT-inspired patch-only encoder. Add matched mean-pooling and ordinary class-attention controls where feasible. Question: do improvements arise from a reader, architectural routing, extra parameters, or training budget?
3. **Introduce semantic supervision for weak localization.** Use image disease labels through a multiple-instance objective or class-query readout. Question: can the model distinguish disease evidence from shared normal anatomy and scanner artifacts? A classifier can be an internal training signal while the deliverable remains dense features/masks.
4. **Build and audit pseudo-labels.** Turn reliable disease-conditioned evidence into foreground seeds, use reliable normal/background cues, and retain an ignore/uncertain region. Explore feature affinity and spatial constraints for propagation. Question: can seeds expand without crossing into normal tissue?
5. **Train a mask predictor if justified.** Use pseudo-labels and consistency, document their noise, and compare with simpler direct localization. Question: does this improve extent and boundaries, rather than just produce smoother pictures?
6. **Compare adaptation fairly.** Frozen, LoRA and full fine-tuning should share splits, augmentations, objective, selection protocol and an explicitly reported compute budget. Re-extract features after any backbone change. Question: which adaptation improves held-out spatial performance without losing generality?

A patch-level multiple-instance illustration: let s_(i,c) be disease-c evidence at patch i; aggregate by g_c=tau log[(1/N) sum_i exp(s_(i,c)/tau)]. Tau>0 controls whether aggregation emphasizes a peak or behaves more like an average. Train g against the image label, then inspect patch evidence. This is a possible research baseline, not an EDIT equation, and even perfect bag-level classification does not uniquely identify lesion boundaries.

For image m, layer l and head h, a transparent sink statistic is S_(m,l,h)=(1/N) sum_(i=1..N) A_(m,l,h)[i,CLS]. This is average patch-query mass sent to CLS. Report its distribution, not only a mean. Attention entropy is -sum_j A_ij log(A_ij); log is natural logarithm and 0log0 is taken as zero. Lower entropy means concentrated routing, not necessarily better or worse routing. Evaluate associations with mask quality; do not assume one implies the other.

A spatial smoothness prior can suppress noise yet erase small lesions, while attention spread can improve coverage yet cross tissue boundaries. Evaluate both failure modes. Normal images are useful negative controls but are not guaranteed to be free of every incidental abnormality. Domain differences, acquisition artifacts, duplicate images and patient overlap require explicit auditing.

For a credible report, save data manifests and patient split policy, model/weight identifiers, image geometry, random seeds, configuration, checkpoint, optimizer settings, attention extraction convention, cache identity, predicted probability maps, mask thresholds, validation-selection rule and per-patient metrics. Cache dense features only while the extractor is frozen; a changing backbone makes its earlier cache stale.

Use patient-level resampling for uncertainty when multiple scans per person are correlated. Report foreground and per-class overlap, false-positive burden on controls, boundary quality where reference annotations support it, and subgroup failures. A tiny image-classification improvement cannot substitute for those measurements.

## 14. What is established, what is uncertain, and what to ask

Established by the described graph: encoder patches cannot attend to CLS because CLS is absent from that stream. Supported by the reported experiments: favorable results for several classification settings and ADE20K segmentation, at added compute cost. Illustrated but not comprehensively established: the claimed interpretability mechanism. Not established: that CLS is the unique cause of observed gains; that other sinks cannot appear; that DINOv2 OCT lesions improve; that no-mask training recovers precise boundaries.

Missing or insufficiently isolated details include the complete Figure 1 statistic; exact attention-map processing; all decoder initialization/projection/bias and normalization-sharing settings; segmentation attachment details; comparable seed uncertainty; a complete factorial ablation of layer alignment, sharing, token separation and decoder capacity; and an author implementation/checkpoint link located in the paper. Absence of a located link is not proof that no implementation exists elsewhere.

Questions worth bringing to the meeting:

- Are we using EDIT as a diagnostic hypothesis, as an aggregation head, or as an architecture we intend to retrain?
- Which lesion ontology and evaluation masks can support the claim of precise segmentation?
- Does DINOv2 show the same incoming-CLS behavior that Figure 1 reports for DeiT3?
- Would registered DINOv2, mean pooling or a conventional class-attention head explain the same improvements?
- Which experiment separates improved class recognition from improved lesion coverage?
- How will we preserve patch-to-original-image coordinates and avoid losing lesions to cropping?
- What evidence would make us reject, rather than merely decorate, our preferred hypothesis?

One accurate meeting summary is: “EDIT separates patch feature processing from global CLS aggregation using a shared, layer-aligned cross-attention decoder. Its ADE20K results suggest useful dense representations, but that experiment is pixel-supervised. For our OCT problem, I propose first measuring the same attention behavior in DINOv2, then testing whether a controlled modification improves disease-conditioned localization and held-out lesion overlap under an explicitly weak training protocol.”
