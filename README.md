# Axis-Aware Local–Global Feature Fusion for Robust Deceptive Chart Detection

**Proposed method: SALF-DINO | Target journal: IEEE Access | Manuscript alignment: 27 November 2026 | Archived experimental evidence: 26 November 2026**

**Authors:** Yuhefizar; Juanda Hakim Lubis; Mazlina Abdul Majid; Agus Perdana Windarto; Ronal Watrianthos.

All **21/21 model–seed runs** are validated: seven configurations, each with seeds 42, 123 and 2025. This release supersedes the original 15-run and interim 20-run evidence snapshots. This README follows the 16-page IEEE Access submission manuscript dated 27 November 2026 (8 tables and 11 figures). All original experimental records are retained. No acceptance, publication or assigned DOI is claimed.

**Manuscript provenance:** `SALF_DINO_IEEE_Access_Official.pdf` (SHA-256: `f5c7f624988960fdef3ca0f91ccd9d445a6cf42637932e7ac47a25332ddb37c5`). The manuscript figure assets below are copied directly from its matching LaTeX package; archived figures remain separately available.

## Abstract and scientific positioning

SALF-DINO integrates a frozen DINOv3-L/16 global descriptor, attention over predefined chart-border strips, local depthwise patch refinement and multiplicative gated residual fusion. On the audited synthetic HVPD-DVCS split, it achieves 97.53 ± 0.21% held-out macro-F1, compared with 90.13 ± 0.20% for frozen DINOv3 global pooling and 87.99 ± 0.19% for SwinV2 Tiny. Capacity-preserving follow-up comparisons support the fixed border prior relative to content-ranked regional aggregation (+0.46 percentage points, 95% paired group-bootstrap interval +0.12 to +0.83) and multiplicative gating relative to the tested learned additive residual alternative (+0.59 points, interval +0.19 to +1.00). The difference over axis-only remains unresolved (+0.20 points, interval crossing zero). The study reports category errors, corruption performance and computational trade-offs. These are benchmark-specific results, not proof of real-world generalization or superiority to fully fine-tuned published systems.

## Research questions and main contributions

RQ1 (C1) asks whether axis-aware local–global fusion improves overall classification and reduces truncated-Y-axis errors relative to frozen-backbone baselines under a shared group-disjoint protocol. RQ2 (C2) examines the contributions of border aggregation, local refinement and multiplicative fusion through pathway ablations, equal-capacity controls and paired group-bootstrap uncertainty. RQ3 (C3) investigates absolute and relative performance under controlled image degradation and associated parameter and throughput trade-offs.

- **C1 — Axis-aware structural feature fusion:** a task-specific chart-border spatial prior integrated with local and global frozen DINOv3 features, without axis-coordinate annotation (binary supervision is still required).
- **C2 — Capacity-controlled component validation:** three-seed pathway ablations and two equally parameterized controls, with paired held-out-group inference. The controls were designed after the initial results, and reuse the test benchmark; they are exploratory follow-up evidence.
- **C3 — Robustness and computational trade-offs:** matched JPEG, blur and resolution degradation plus parameter counts and recorded throughput.

The novelty is the chart-specific structural integration and its controlled evidence, not attention, convolution or residual fusion individually.

## Table 1 — Related-work positioning

**Table 1. Comparison of representative methods for deceptive chart detection.** Citation numbering follows the final IEEE Access manuscript (references [1]–[14]).

| Study | Primary objective | Technical approach | Direct relevance and distinction |
|---|---|---|---|
| Lo and Qu [3] | Detect misleading charts | Prompt-based multimodal LLM analysis | Reasoning-focused detection; different evaluation protocol |
| Das and Mueller [4] | Detect, explain, and repair charts | Interactive multimodal LLM dashboard | Interpretability and remediation |
| Song et al. [9] | Detect edited chart images | Watermarking and intent inference | Image tampering differs from deceptive original chart encoding |
| Chen et al. [6] | Deconstruct chart layouts | SVG semantic and spatial extraction | Shows the value of axes and layout representation |
| Zhou et al. [5] | Recover chart knowledge | Object detection, OCR, knowledge graphs | Structural inspiration rather than a binary HVPD classifier |
| Liu et al. [10] | General visual representation | Swin Transformer V2 | Independent architectural comparator |
| Xu et al. [11]; Shi et al. [12] | Fine-grained visual classification | Multi-granularity selection and local refinement | Establish prior art for local–global feature modeling |
| Maciborski et al. [7] | Deceptive chart classification | DINOv3-L/16 using HVPD | Primary methodological predecessor; fully fine-tuned, not protocol-matched |
| Tonglet et al. [13] | Misleading-chart benchmark | Misviz real and synthetic chart collections | External benchmark; not evaluated here |
| **This study (SALF-DINO)** | Deceptive chart classification | DINOv3, axis-region attention, local refinement, gated fusion | Chart-border prior; matched pathway and equal-parameter control comparisons |

**Important comparison boundary:** Maciborski et al. [7] reported **98.09% macro-F1** under a **fully fine-tuned** DINOv3 setup. Our **90.13%** frozen DINOv3 global-average baseline is separately trained on our audited split. These numbers cannot be treated as results of a like-for-like cross-paper comparison.

## Table 2 — Dataset and source images

The **Harmful Visual Plots Dataset (HVPD)** includes the Deceptive Visualization Classification Subset (DVCS), used for the paper's binary deceptive-chart task. The published DVCS class/category breakdown is:

**Table 2. Published composition of HVPD-DVCS.**

| Category | Deceptive | Non-deceptive | Total |
|---|---:|---:|---:|
| Truncated Y axis (`srtAxY`) | 4,200 | 4,200 | 8,400 |
| Two Y axes (`twoYaxes`) | 2,046 | 512 | 2,558 |
| 3D pie charts (`3dpie`) | 1,016 | 3,072 | 4,088 |
| Colors and missing scales (`colNoScl`) | 2,560 | 0 | 2,560 |
| Trend hiding through stacking (`trdStck`) | 2,228 | 4,646 | 6,874 |
| **Total** | **12,050** | **12,430** | **24,480** |

The audit used 24,480 valid synthetic DVCS charts and excluded 187 auxiliary web examples. Published category totals and the exact experimental split serve different purposes; the latter is documented in [`data/split_manifest.csv`](data/split_manifest.csv). Because `colNoScl` contains only deceptive ground truth, per-category evaluation reports deception recall/error counts rather than binary-class macro-F1.

### Figure 1. Original label-verified HVPD-DVCS training charts

Source series `srtAxY_0`, training group 4089: non-deceptive (left, label 0) and deceptive (right, label 1). Neither is a model prediction.

| Non-deceptive | Deceptive |
|---|---|
| ![Non-deceptive training chart](figures/manuscript_20261127/figure_01_1.png) | ![Deceptive training chart](figures/manuscript_20261127/figure_01_2.png) |

Source provenance: [`data/representative_samples_manifest.csv`](data/representative_samples_manifest.csv). A wider nine-panel category overview is available separately at [`figures/Fig_HVPD_DVCS_Representative_Train_Samples.png`](figures/Fig_HVPD_DVCS_Representative_Train_Samples.png), without substituting it for the paper's Figure 1.

The group-disjoint partition uses source-series identities when available and perceptual-hash near-duplicate groups (Hamming-distance threshold 4). Group sets are mutually disjoint; unknown latent source-series relationships remain a limitation. The common test set contains 1,257 non-deceptive and 1,214 deceptive charts from 733 groups.


## Methods — Figures 2–3 and Table 3

### Figure 2. Research framework

The initial 15 runs and six subsequent controls use the same data identities, frozen encoders, training settings and evaluation procedure. Follow-up controls reuse the benchmark and are not external confirmation.

![Figure 2. Final research framework](figures/manuscript_20261127/figure_02.png)

*Figure 2. Research framework linking the primary predecessor [7], independent architecture reference [10], and structural/local-feature literature [5], [6], [11], [12] to the common protocol. The two equal-capacity controls are exploratory follow-up comparisons.*

### Figure 3. Architecture and control design

DINOv3-L/16 produces a 16 × 16 spatial token grid (256 tokens, 1024 channels). Global mean pooling gives g. Left, bottom and right strips use width max(1, round(0.20 × 16)) = 3 patches; regional means r are combined by learned query/key attention scaled by sqrt(1024) to give a. Local refinement uses a 3 × 3 depthwise convolution, GELU, 1 × 1 pointwise projection and global average pooling to give l. The projected correction and gate are c = Wc[a;l] + bc and z = sigmoid(Wz[g;a;l] + bz); the fused feature is f = g + z ⊙ c. A linear head outputs two logits. Axis-only zeroes l; local-only zeroes a while retaining the implemented head.

The equal-capacity content-region control sorts tokens by mean squared activation and pools three ranked groups instead of the fixed spatial strips. The additive residual control retains all projections and uses f = g + c + 0.5 tanh(Wz[g;a;l] + bz), replacing multiplicative gating rather than simply deleting parameters. Each has exactly 8,403,970 trainable parameters.

![Figure 3. Final architectural comparison](figures/manuscript_20261127/figure_03.png)

*Figure 3. B1: adapted frozen DINOv3; B2: SwinV2 Tiny; P: SALF-DINO. N1: axis-adjacent border attention; N2: local patch refinement; N3: gated residual fusion. K1 and K2 are equal-capacity alternatives to N1 and N3. Solid arrows represent computational flow; dashed arrows denote alternative configurations.*

### Table 3. Shared experimental settings

| Component | Configuration |
| --- | --- |
| Dataset | 24,480 synthetic DVCS charts; fixed group-disjoint split |
| Train / validation / test | 19,544 / 2,465 / 2,471; 733 held-out groups |
| Input | 256 × 256 RGB, bicubic resize, ImageNet normalization |
| Preprocessing | Shared mild Gaussian blur (probability 0.15) or JPEG recompression (0.15); no flips |
| Models | DINOv3 global; SwinV2 Tiny; SALF-DINO; axis-only; local-only; content-region; additive residual |
| Seeds | 42, 123, 2025; 21 validated runs |
| Optimization | AdamW; head LR 5e-4; weight decay 0.05; 2 warm-up epochs; cosine decay |
| Loss and precision | Cross-entropy with label smoothing 0.2; mixed precision |
| Budget | Up to 20 epochs; batch 2; accumulation 8; clip gradient norm 1 |
| Selection | Validation macro-F1; patience 5; minimum delta 0.0005; minimum 5 epochs |
| Recovery | Best/latest checkpoints with optimizer, scheduler, scaler and RNG state |
| Evaluation | Clean test, per-category errors, paired bootstrap (2,000 replicates), corruptions, parameters and throughput |
| Split SHA-256 | c8fc29542853326611668612b0444b7c044853e9ca483c591fba65bbc86b4d7a |

## Results and Discussion — Tables 4–8 and Figures 4–11

### Table 4. Held-out classification performance (RQ1/C1)

| Model | Macro-F1 mean ± sample SD (%) | Deceptive recall (%) |
| --- | --- | --- |
| SALF-DINO | 97.53 ± 0.21 | 97.78 |
| Axis-only | 97.33 ± 0.29 | 96.98 |
| Local-only | 96.87 ± 0.24 | 97.50 |
| DINOv3 global | 90.13 ± 0.20 | 95.25 |
| SwinV2 Tiny | 87.99 ± 0.19 | 90.50 |
| Content-region control | 97.07 ± 0.23 | 97.72 |
| Additive residual control | 96.94 ± 0.10 | 96.84 |

All values use three seeds. The full model has the highest mean among the tested seven configurations. The frozen DINOv3 comparison is not the fully fine-tuned predecessor.

![Figure 4. Held-out macro-F1](figures/manuscript_20261127/figure_04.png)

*Figure 4. Mean and sample SD of held-out macro-F1, three seeds per configuration.*

#### Per-seed macro-F1 (%)

| Model | 42 | 123 | 2025 |
| --- | --- | --- | --- |
| SALF-DINO | 97.65 | 97.65 | 97.29 |
| Axis-only | 97.57 | 97.41 | 97.00 |
| Local-only | 96.84 | 97.13 | 96.64 |
| DINOv3 global | 90.20 | 90.28 | 89.90 |
| SwinV2 Tiny | 88.14 | 87.78 | 88.06 |
| Content-region control | 96.80 | 97.21 | 97.21 |
| Additive residual control | 96.84 | 97.04 | 96.92 |

### Table 5. Paired group-bootstrap comparisons (RQ2/C2)

| Comparator | Mean difference (pp) | 95% interval (pp) |
| --- | --- | --- |
| DINOv3 global | +7.41 | +6.38 to +8.45 |
| SwinV2 Tiny | +9.54 | +8.42 to +10.71 |
| Axis-only | +0.20 | -0.15 to +0.54 |
| Local-only | +0.66 | +0.32 to +1.02 |
| Content-region control | +0.46 | +0.12 to +0.83 |
| Additive residual control | +0.59 | +0.19 to +1.00 |

The final archived follow-up bootstrap replaces the interim capacity-control interval. Both equal-capacity contrasts exclude zero in these conditional intervals. The full-model advantage over axis-only is uncertain; no claim of universally beneficial gating or local–global synergy is warranted. Intervals quantify held-out-group sampling conditional on the fitted networks; they do not capture all possible training seeds or external distributions. These are pairwise intervals, not multiplicity-adjusted simultaneous inference.

### Figure 5. Paired held-out-group bootstrap intervals

| Frozen-backbone contrasts | Pathway and equal-capacity contrasts |
|---|---|
| ![Baseline contrasts](figures/manuscript_20261127/figure_05_1.png) | ![Component contrasts](figures/manuscript_20261127/figure_05_2.png) |

*The panels use different horizontal scales. Dashed lines denote zero; intervals are pairwise and conditional on fitted models.*

### Table 6. Truncated-Y-axis errors (RQ1/C1)

| Model | Mean errors | False negatives | False positives |
| --- | --- | --- | --- |
| SALF-DINO | 26.7 | 12.7 | 14.0 |
| Axis-only | 32.3 | 18.7 | 13.7 |
| Local-only | 30.0 | 13.3 | 16.7 |
| DINOv3 global | 89.7 | 16.0 | 73.7 |
| SwinV2 Tiny | 147.0 | 60.7 | 86.3 |
| Content-region control | 29.7 | 12.3 | 17.3 |
| Additive residual control | 31.3 | 15.0 | 16.3 |

The 872-chart srtAxY subset contains 436 samples in each binary class. Compared with frozen DINOv3 global pooling, SALF-DINO primarily reduces false positives. The capacity-controlled improvement is not a guarantee of fewer false positives on every seed.

![Figure 6. Mean srtAxY false positives and false negatives](figures/manuscript_20261127/figure_06.png)

*Figure 6. Mean false-positive and false-negative counts on the same 872-chart test subset.* Total errors decrease by approximately 70.3% and false positives by approximately 81.0% relative to frozen DINOv3. The srtAxY deceptive-class recalls are 97.09% (SALF-DINO), 96.33% (DINOv3), and 86.09% (SwinV2).

### Figure 7. Actual corrected classifications

[Final panel (a): corrected false positive (PDF)](figures/manuscript_20261127/figure_07_1.pdf) | [Final panel (b): corrected false negative (PDF)](figures/manuscript_20261127/figure_07_2.pdf)

![Archived qualitative case preview](figures/paper/Figure_S2_Heldout_srtAxY_Corrected_Errors_Seed42.png)

The two actual seed-42 test charts illustrate a baseline false positive and false negative corrected by SALF-DINO. They are illustrative, not independent validation. See the [case manifest](data/srtaxy_qualitative_cases_manifest.csv).

### Figure 8. Class-normalized confusion matrices

[Final Figure 8 (PDF)](figures/manuscript_20261127/figure_08.pdf)

Mean row percentages across three seeds, with the same test support (class 0: 1,257; class 1: 1,214). Class 0 denotes non-deceptive; class 1 denotes deceptive.

| Model | True negative (%) | False positive (%) | False negative (%) | True positive (%) |
|---|---:|---:|---:|---:|
| SALF-DINO | 97.30 | 2.70 | 2.22 | 97.78 |
| DINOv3 global | 85.20 | 14.80 | 4.75 | 95.25 |
| Content-region | 96.45 | 3.55 | 2.28 | 97.72 |
| Additive residual | 97.03 | 2.97 | 3.16 | 96.84 |

These class-conditional rates are not calculated by pooling repeated predictions as independent observations.

### Figure 9. Residual category-wise errors

![Figure 9. Category-wise error rates](figures/manuscript_20261127/figure_09.png)

| Category | Held-out support | Mean SALF-DINO errors (rounded) |
|---|---:|---:|
| srtAxY | 872 | 26.7 |
| trdStck | 696 | 32.7 |
| colNoScl | 253 | 1.0 |
| twoYaxes | 255 | 0.3 |
| 3dpie | 395 | 0.3 |

Trend hiding through stacking remains the largest category-specific error rate (4.69%), followed by truncated axes (3.06%); rates are computed from unrounded counts. The colNoScl subset contains only deceptive charts. These findings do not establish a universal solution to chart deception.

### Table 7. Controlled corruptions (RQ3/C3)

| Model | JPEG Q40 | Gaussian blur | Down/up-sampling |
| --- | --- | --- | --- |
| SALF-DINO | 95.21 | 95.21 | 93.21 |
| Axis-only | 94.73 | 94.51 | 92.33 |
| Local-only | 94.39 | 94.56 | 91.14 |
| DINOv3 global | 87.56 | 89.09 | 85.94 |
| SwinV2 Tiny | 86.21 | 83.74 | 82.37 |
| Content-region control | 94.86 | 94.98 | 92.51 |
| Additive residual control | 94.02 | 94.63 | 91.72 |

All scores are mean macro-F1 (%) on the same held-out images. The full model retains the highest absolute performance, not uniformly smaller degradation from clean scores. Blur uses a 5 × 5 kernel and sigma 1.2; downsampling uses roughly one-third of the input side. Signed changes are corrupted minus clean macro-F1.

![Figure 10. Absolute corrupted-input macro-F1](figures/manuscript_20261127/figure_10.png)

*Figure 10. Absolute macro-F1 under the three controlled corruptions.*

### Figure 11. Clean-to-corrupted performance loss

![Figure 11. Clean-to-corrupted macro-F1 loss](figures/manuscript_20261127/figure_11.png)

SALF-DINO loses 2.32, 2.32 and 4.32 percentage points under JPEG, blur and down/up-sampling, respectively. DINOv3 global loses only 1.03 points under blur and 4.19 under downsampling, despite lower absolute scores. Figure 11 displays positive loss magnitudes from unrounded means; Equation (4) uses the opposite sign (corrupted minus clean).

### Table 8. Parameter counts and recorded throughput

| Model | Total parameters (M) | Trainable (M) | Images/s |
| --- | --- | --- | --- |
| SALF-DINO | 311.48 | 8.403970 | 13.3 |
| Axis-only | 311.48 | 8.403970 | 13.0 |
| Local-only | 311.48 | 8.403970 | 12.4 |
| DINOv3 global | 303.08 | 0.002050 | 11.3 |
| SwinV2 Tiny | 27.58 | 0.001538 | 30.7 |
| Content-region control | 311.48 | 8.403970 | 13.0 |
| Additive residual control | 311.48 | 8.403970 | 12.8 |

Throughput is descriptive across runs, not a synchronized hardware latency benchmark. SALF-DINO is substantially larger than the linear DINOv3 head and SwinV2 comparator; it is not claimed to be computationally superior.

## Answers to the research questions (Section IV-G)

- **RQ1 / C1:** Within the shared frozen-backbone HVPD-DVCS protocol, SALF-DINO improves held-out macro-F1 and reduces truncated-axis errors mainly by reducing false positives.
- **RQ2 / C2:** The paired pathway and equal-capacity contrasts favor fixed border aggregation over the tested content-ranked grouping and multiplicative fusion over the tested additive residual rule. The incremental benefit over axis-only remains uncertain. The follow-up controls reuse the benchmark and are exploratory.
- **RQ3 / C3:** SALF-DINO achieves the highest absolute corrupted-test macro-F1 among the seven tested configurations, but not uniformly better relative retention or computational economy.

## Reproducibility and release files

The exact paper figure assets are in [figures/manuscript_20261127/](figures/manuscript_20261127/). Their [SHA-256 manifest](figures/manuscript_20261127/SHA256SUMS.txt) identifies the source files; historical experiment graphics and figure-generation resources remain separate.

- [Final raw evidence: 126 files (21 runs × six files)](results/final_20261126/raw/)
- [Per-seed metrics](results/final_20261126/per_seed_metrics.csv), [model summary](results/final_20261126/model_summary.csv), [confusion matrices](results/final_20261126/confusion_matrices.csv)
- [Paired group-bootstrap results](results/final_20261126/paired_group_bootstrap.csv), [final follow-up bootstrap manifest](results/final_20261126/followup_bootstrap_manifest.json)
- [Category error summary](results/final_20261126/category_error_summary.csv), [srtAxY errors](results/final_20261126/srtaxy_errors.csv), [corruption metrics](results/final_20261126/corruption_summary.csv), [model cost](results/final_20261126/throughput.csv)
- [Immutable split](data/split_manifest.csv), [raw-evidence SHA-256 manifest](results/final_20261126/release_manifest.json), [figure provenance and hashes](results/final_20261126/figure_manifest.json)
- [Six follow-up notebooks, output-cleared copies](notebooks/final_controls/), [original study notebooks](notebooks/), [plot regeneration script](scripts/plot_final_release.py)
- [Final detailed results and discussion](docs/RESULTS_AND_DISCUSSION_FINAL_20261126.md), [RQ and contributions](docs/RQ_CONTRIBUTIONS_FINAL_20261126.md)
- [Historical interim README](docs/README_INTERIM_20261126.md); legacy root results and paper-extracted figures retain the original 15-run snapshot.

To regenerate the figures, install matplotlib, numpy and Pillow in a Python environment, then run python scripts/plot_final_release.py from the repository. The regeneration script produces the archived release graphics, not necessarily byte-identical copies of the final manuscript figures. The separately preserved final manuscript assets match the corresponding LaTeX source files. Figures 1 and 7 retain the original source-chart provenance. Checkpoints remain archived separately in the research workspace; no API keys or large weights are redistributed.

## Limitations and source attribution

The fixed spatial prior is not actual axis localization. HVPD-DVCS is synthetic, with no independent real-world test in this study. Additional controls were designed after the initial results and reuse the held-out set. The bootstrap is conditional on fitted models; robustness is limited to the tested degradations; timing is descriptive. The full model does not establish a decisive advantage over axis-only. The tested additive alternative is not a constant-gate knockout, and the content-ranked alternative is not every possible equal-capacity head.

Primary predecessor: Maciborski, Struniawski and Wierzbicki, *Combating Visual Misinformation: Automated Detection of Deceptive Chart Design Using Vision Transformers*, IEEE Access (2026), https://doi.org/10.1109/ACCESS.2026.3697128. Its 98.09% fully fine-tuned score is not a protocol-matched comparison.

Architecture sources: Liu et al., *Swin Transformer V2*, CVPR (2022), https://doi.org/10.1109/CVPR52688.2022.01170; Siméoni et al., *DINOv3*, https://arxiv.org/abs/2508.10104. Source dataset: [HVPD](https://huggingface.co/datasets/WieszczUrsynowa/HVPD-HarmfulVisualPlotsDataset), subject to source terms. Source terms apply; no paper DOI or acceptance is claimed.

## Funding and acknowledgment

The manuscript reports no external funding. The authors acknowledge OpenAI ChatGPT for assistance with manuscript drafting/refinement (Abstract and Sections I–V), code development, and scientific figure preparation. Empirical results and quantitative visualizations are based on archived experimental records. The authors retain full responsibility for scientific content, accuracy, interpretation and conclusions.
