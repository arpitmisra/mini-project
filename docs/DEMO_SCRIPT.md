# Demo script: presenting the OCT patch explorer

A talk track you can read almost word for word. Total time about 12–15 minutes: slides 1–3 (4 min), live demo (6–7 min), slides 5–7 (4 min), then questions. Lines in *italics* are stage directions; everything else is what you say.

The numbers below come from the CNV demo scan (`CNV-1016042-1.jpeg`) and the 200-scan audit run on 27 November 2026. If you open a different scan, the dashboard shows its own numbers in the right-hand panel; read those instead.

## Before the meeting (5 minutes)

1. Build the demo pages (reuses saved results if they already exist):

   Windows, from the project folder (use whichever environment has PyTorch and Transformers installed; on the presenting laptop that is `outputs\baseline-env`):
   ```powershell
   outputs\baseline-env\Scripts\python.exe oct.py demo data\OCT2017
   ```
   Mac:
   ```bash
   bash oct.sh demo "$HOME/Downloads/OCT2017"
   ```

2. Open `outputs/demo/index.html` in the browser. Click **CNV** to open its dashboard, then go back. Leave the index tab open.
3. Make the browser full screen (F11 on Windows, Ctrl+Cmd+F on Mac) and zoom so the scan and the right-hand panel fit on one screen (Ctrl/Cmd and minus or plus).
4. Open the slide deck in a second tab or window.
5. Optional: tick **Show speaker notes** in the dashboard tour. The yellow box shows a one-line reminder for each step.

Controls you will use: **Next →** (or the right arrow key / clicker), clicking on the scan to pick a patch, and the **Show** buttons above the scan.

---

## Part 1 — Slides 1 to 3 (about 4 minutes)

### Slide 1 — Title

"Good morning. Today I'm handing over the OCT project. I'll go through the question, what I built, a live demo of the patch explorer, one concrete finding about attention inside DINOv2, an honest account of what is and isn't shown yet, and the decisions I need from you to continue."

### Slide 2 — The research question

"The question is: can we segment the diseased areas of an OCT scan precisely when training gives us only one disease label per image?

We have about 83,000 training scans, each labelled CNV, DME, drusen or normal, and no pixel annotations.

The core difficulty is that a label doesn't pin down a mask. If 'CNV' means 'there's a lesion somewhere', then one abnormal pixel, the true lesion and the entire scan all earn the same label. A classifier can also be right from a single patch and miss most of the lesion. So any method needs extra assumptions — good pretrained features, spatial consistency, normal references — and we have to test each one."

### Slide 3 — What exists today

"Here's what exists. Each scan is cropped to 224 by 224 pixels and cut into a 16 by 16 grid — 256 patches. A frozen DINOv2 small model, trained without any labels, turns every patch into a vector of 384 numbers, plus one summary vector called CLS. Those vectors are saved and can be inspected.

It's tested on Mac, Windows and Linux, and the PyTorch and MLX versions agree to five decimal places. There's also an optional self-supervised LoRA or full fine-tuning step, but I've only checked that it runs, not that it helps. And to be clear: nothing yet uses the disease labels or produces masks.

Let me show you what these features look like."

*Switch to the browser.*

---

## Part 2 — Live demo (about 6–7 minutes)

### The index page

*On `outputs/demo/index.html`.*

"This page was made by one command. It picked the first test scan from each class plus a random-noise image as a control, and ran the model on each — about 30 seconds on my laptop's CPU. Everything is saved, so it works offline.

The chart at the bottom shows something I'll come back to. Let's open the CNV scan."

*Click the CNV card.*

### Step 1 — The scan the model sees

"This is exactly what the network receives: the 224 by 224 crop. The grid shows the 256 patches; each becomes a vector of 384 numbers. The chip at the top says 'CNV', but that's just the folder name — the model never saw it.

One thing to check first: is the region we care about inside this crop? The edges of the original scan can be cut off."

*Press Next.*

### Step 2 — Pick one patch

"The yellow box is the selected patch. The page starts on the brightest patch near the centre, which is usually a bright retinal layer. Everything from now on is measured from this patch's point of view. I can click anywhere to change it."

*Optionally click a patch in the dark area above the retina, then click back on the retinal band.*

*Press Next.*

### Step 3 — Where does this patch look? (attention)

"Inside the transformer, every patch has an attention budget of 100 percent that it spreads over all 257 tokens. Darker blue means it takes more information from there.

*Read from the right panel:* This patch, number 121, spends about 8 percent on the CLS summary token, 9 percent on itself, and 83 percent on the other patches. Its strongest neighbour, patch 105, gets about 7 percent — 19 times an even share.

And attention goes one way: patch 105 gives only about 2.5 percent back. So this isn't a similarity, it's routing."

*Optional: change **Attention head** from 'Average of 6 heads' to head 4 or 5 to show heads behave differently, then set it back.*

*Press Next.*

### Step 4 — Which patches look alike? (feature similarity)

"This is a different question: not where the patch looks, but which patches end up with a similar description at the end of the network. We compare the 384-number vectors with cosine similarity — 1 means the same direction.

*Point at the band:* Notice the bright patches follow the same retinal layer. Its most similar patch scores about 0.9, while a typical patch scores about 0.4.

Similar doesn't mean 'same lesion'. But this is exactly the raw material a weakly supervised method would use to spread a few confident labels to neighbouring patches."

*Optional: click a patch in the vitreous above the retina and show that it matches other background patches instead.*

*Press Next.*

### Step 5 — Where does the summary token look? (CLS readout)

"Now the reverse: where does the CLS summary token collect its information? If we train a disease classifier on CLS, these are the patches it relies on.

In the last block, CLS spreads its attention fairly widely: its ten strongest patches take only about 13 percent. That's a useful warning: a classifier's evidence and a lesion's full extent are different things."

*Optional: drag the **Block** slider from 12 down to 1 to show how the readout changes with depth.*

*Press Next. The page scrolls to the chart.*

### Step 6 — The attention-sink check (EDIT paper)

"This is the question from the EDIT paper we discussed. EDIT argues that in vision transformers, patches over-attend to the CLS token — an 'attention sink' — which may crowd out patch-to-patch interaction.

The map shows how much each patch sends to CLS. The chart shows it for all twelve blocks, as a multiple of an even share. One means no special pull. An even share is 1 in 257 — about 0.4 percent.

*Point at the black line:* On this scan it's far above 1 in every block, highest in blocks 1 and 11.

I then measured this properly on 200 test scans, 50 per class, which I'll show on a slide in a moment."

*Press Next.*

### Step 7 — Does input scaling matter?

"You asked about normalization. DINOv2 was trained with ImageNet mean and standard deviation. Here I switched to just dividing by 255 — same image, same weights.

*Click the two **Input scaling** buttons back and forth.*

The maps change a little but not much. In the table, the same patch keeps a cosine similarity of about 0.88 between the two inputs. Whether that difference matters for segmentation can only be decided by a downstream test, not by how the maps look."

*Press Next.*

### Step 8 — What this does and does not show

"To be clear about scope: this is a microscope for the representation, not a segmenter. It shows how a frozen, self-supervised model routes and compares information on a real OCT scan, with exact, reproducible numbers. It doesn't show where the lesion is — no labels or masks were used, and attention isn't a lesion probability.

The next step is to connect the disease labels to these patch features."

*Optional, if time: click **← All demo scans** and open the NORMAL scan to show the same tour works on any scan. Then switch back to the slides.*

---

## Part 3 — Slides 5 to 7 (about 4 minutes)

### Slide 5 — Finding: a strong attention sink in frozen DINOv2

"Here's the measured result. On 200 OCT test scans — 50 per class, 113 different patient IDs — the average patch sends about 40 percent of its attention to CLS in blocks 1 and 11. An even share would be 0.39 percent, so that's roughly 100 times. Even the lowest block, the last one, is about 15 times.

Two things stand out. First, all four diagnoses give almost the same curve, so this is a property of the model, not of the disease. Second, random noise gives a different curve, so it does depend on the image content.

Two caveats. EDIT doesn't fully specify how it computed its figure, so this is a related measurement, not an identical one. And a large attention weight doesn't prove harm. Whether reducing it helps lesion localisation is an experiment we'd still have to run."

### Slide 6 — What the evidence supports, and what it doesn't

"To be precise about claims. Measured: the software is reproducible; the sink is real and consistent; input scaling changes features only modestly on the four scans I checked.

Not shown: any segmentation accuracy, that removing the sink helps, that LoRA or fine-tuning helps, or any clinical value of these maps."

### Slide 7 — Plan and decisions

"The plan, in order. First, define with you what a mask should outline for each label. Second, a simple, honest baseline: a multiple-instance head on these frozen patch features, trained with image labels only. Third, pseudo-masks from confident patches, keeping uncertain areas unlabelled instead of forcing them to background. Fourth, evaluate on a small held-out set with expert masks — training stays weakly supervised, but 'precise' can only be claimed against masks. Only then compare LoRA, full fine-tuning and sink-free variants.

The decisions I need from you are on the right: the lesion definition, where evaluation masks come from, the split policy, and the compute budget and who continues. The full details are in the written report. Thank you — happy to take questions."

---

## Likely questions and short answers

**"Is the attention map a segmentation?"**
No. It's a routing weight inside one block, computed before mixing values. It can follow anatomy, but it was never trained to mark lesions and has no threshold that means 'lesion'.

**"Why DINOv2 and not a model trained on retinal images?"**
DINOv2 has strong dense features without labels and a reliable public checkpoint. A retinal model such as RETFound is a sensible comparison later, under the same downstream test.

**"How sure are you about the 40 percent?"**
It's the median over 200 scans and very stable: the 5th to 95th percentile is within about ±20% of the median at every block. But several scans come from the same patient, and it's one model at one resolution, so I'd call it descriptive, not a statistical test.

**"Does the sink hurt us?"**
Unknown. High attention to CLS isn't proof of harm. The test is to compare localisation with and without it — for example a DINOv2 checkpoint with register tokens, or an EDIT-style patch-only encoder — under the same evaluation.

**"Why not just train a classifier and use Grad-CAM?"**
That's a reasonable baseline, and it's in the plan as the multiple-instance step. Its known weakness is that it highlights only the most discriminative part, which is exactly the extent problem.

**"Did LoRA help?"**
I don't know yet. I've only run one training step to check it works. A real comparison needs the same splits, objective and compute budget, and a downstream metric.

**"What does 'precisely' mean for evaluation?"**
Dice and IoU against expert masks on held-out, patient-separated scans, plus false positives on normal scans. Without masks we can only show qualitative maps.

**"Can I run this myself?"**
Yes. On your Mac: `bash oct.sh setup`, `bash oct.sh test`, then `bash oct.sh demo` with your dataset folder, and open `outputs/demo/index.html`. The README has the exact steps.
