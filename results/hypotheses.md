# Final hypothesis results

Primary analysis: every configuration scored against the fully fixed labels (`results/tables/`),
3 seeds (0, 1, 2), patient-level bootstrap (1,000 draws). Values are means over seeds ± SD across
seeds; "k/3" = seeds whose 95% bootstrap CI excludes 0. Label factor includes the widened
`nsr_rhythm` mask (commit 94c1498) and the `pvc` fix extended to CPSC 2018 (commit 69e8452).
Figures: `results/figures/fig1`–`fig6`. Pre-PVC-fix version: `hypotheses_v4_before_cpsc_pvc.md`.

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Labels explain more of the held-out-PTB-XL gap than acquisition | **Supported** | Shapley value of L vs A: AUROC .010 ± .001 (3/3) vs .003 ± .001 (0/3); F1 .070 ± .011 vs .047 ± .013 (both 3/3); Challenge .402 ± .030 vs .048 ± .020 (both 3/3). L > A in every seed on every metric. One fix at a time: `nsr_rhythm` (Challenge .342 of the .467 all-parts effect) and the annotation masks (AUROC .010, F1 .063) carry the effect; the four PTB-XL fixes change the gap by < .02, except `pvc` on the Challenge metric (−.038 on average, sign varies across seeds: −.093, −.043, +.022). |
| H2 | Per-lead normalization narrows the gap to CODE-15% but lowers AUROC for amplitude-dependent diagnoses | **Supported** | CODE-15% macro AUROC .904 → .978 with acquisition on. Held-out low-QRS-voltage AUROC drops with acquisition on at every target with enough cases: PTB-XL −.174 ± .009, Chapman −.059, Georgia −.049, Ningbo −.046 (every seed negative). Poor R-wave progression has too few positives to be scored. |
| H3 | Rate correction (BBSE/EM) recovers ≥ 25% of the F1 gap but little of the AUROC gap | **Falsified** | Median fraction of the F1 gap closed (configs × seeds) is negative at 4 of 5 targets (−26% to −220%); only CPSC improves (BBSE 29%, EM 2%), so BBSE passes 25% at one target of five. The AUROC half holds trivially: per-class prior correction is monotone, so AUROC is unchanged. On the Challenge metric it closes ≥ 25% at CPSC only (41–46%). |
| H4 | Age/sex reweighting closes < 10% of the gap | **Supported** | Shapley value of P as a share of the gap: −17% to +8% in every target × metric cell (largest: CPSC F1 8.1%). The −17% is Chapman Challenge, whose gap is only .013 (share SD 21 points across seeds). In absolute terms P never exceeds .009. |
| H5 | Source-probe accuracy correlates with the gap (Spearman > 0.3) | **Falsified across targets; holds within targets** | Across the 5 targets: ρ = −0.30 (AUROC), −0.10 (F1, Challenge). Within a target, across its 8 configurations × 3 seeds: AUROC ρ = 0.40–0.81 (all > 0.3); F1/Challenge 0.42–0.82 at Georgia, Ningbo, PTB-XL, but ≤ 0.37 at Chapman and CPSC. n = 5 makes the across-target estimate very noisy (it was −0.80 before the NSR mask was widened). |

## Unexplained part of the gap (share of the total gap)

| | Chapman | CPSC | Georgia | Ningbo | PTB-XL |
|---|---|---|---|---|---|
| AUROC | 49% | 77% | 52% | 88% | 73% |
| F1 | 89% | 111%* | 31% | 71% | 49% |
| Challenge | 91% | 35% | 24% | 78% | 45% |

\* The factors' Shapley values sum below zero for CPSC F1, so the unexplained part exceeds the gap.

CPSC's total gaps changed with the PVC fix because its answer key changed (Challenge .245 → .184,
AUROC .041 → .037); the other targets' total gaps are unchanged.

Per-class breakdown (`results/tables/residual_per_class.csv`, fig6): concentrated at CPSC (Brady
44% of AUROC, 50% of F1) and Georgia (Q-wave abnormal 34% of AUROC; prolonged QT 26% of F1),
spread out at Ningbo and PTB-XL (5 classes needed to reach half). Three classes have a known
cross-source labeling difference the label factor does not fix: CPSC's Brady (others label SB;
the held-out model predicts SB on 87% of them and never predicts Brady), Ningbo's AFL (Ningbo
never labels AF; the held-out model calls 78% of them AF), Georgia's prolonged QT (13.4%
prevalence vs ≤ 1% elsewhere).
