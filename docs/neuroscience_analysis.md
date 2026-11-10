# Looking at the model through a neuroscience lens

The point of this document is to connect what the model does with the biology behind the images. Part 1 is background. Part 2 is what I expect to see, written **before** looking at results, so that I am making real predictions and not explaining things after the fact. Part 3 is where the actual findings go.

## 1. What the four scans show

| Scan | What is bright | Why it matters here |
|---|---|---|
| T1 | fat, white matter brighter than grey | anatomy, and the "before" picture for contrast |
| T1 with contrast (T1c) | anywhere gadolinium leaked out of blood vessels | defines enhancing tumor |
| T2 | water | swelling, cysts, necrosis |
| FLAIR | water, except free fluid like CSF which is nulled | swelling stands out because the ventricles go dark |

**Enhancing tumor.** Gadolinium normally cannot cross the blood-brain barrier. High grade gliomas grow leaky new vessels (angiogenesis), the contrast agent escapes into the tissue, and that tissue turns bright on T1c. So enhancement is really a map of barrier breakdown. In scans taken after treatment, radiation damage can also break the barrier, so enhancement does not always mean living tumor (pseudoprogression, radiation necrosis).

**Non enhancing core.** Mostly necrosis: tumor that outgrew its blood supply and died, often sitting inside a ring of enhancement. Necrosis is one of the features that defines glioblastoma.

**Swelling / FLAIR bright area.** Leaky vessels let fluid into the white matter (vasogenic edema). In gliomas this zone also contains tumor cells that have migrated outward along white matter tracts, well past the enhancing edge. On post-treatment scans, scarring and radiation changes look bright on FLAIR too. So this region mixes several things that the image cannot separate.

**Resection cavity** (2024 data). The hole left by surgery. Filled with fluid, sometimes blood products. My model does not have a class for it.

## 2. What I expect, and why

1. **WT will score highest, ET lowest.** Whole tumor is big and FLAIR makes it obvious. Enhancing tumor is small and thin, and Dice punishes small regions hard: being off by one voxel all the way around a thin ring loses a large share of the overlap.

2. **Hiding T1c will wreck ET and barely touch WT.** Enhancement is defined by T1c, there is no other way to see it. If ET survives without T1c the model has found a shortcut and I should be suspicious.

3. **Hiding FLAIR will hurt WT the most.** T2 carries similar information, so the drop may be smaller than for T1c and ET. That would be the redundancy between T2 and FLAIR showing up in the numbers.

4. **Plain T1 will matter least.** Most of what it shows is also in the other three.

5. **Errors will sit on the outer edge of the swelling.** That boundary is a gradient in the tissue itself, and human raters disagree most there too. I expect HD95 to be worse for WT than its Dice would suggest.

6. **ET scores will be all-or-nothing in some patients.** If a patient has no enhancing tumor, the model either predicts none (Dice 1) or predicts a few stray voxels (Dice 0). So I expect the ET mean to be well below the ET median.

7. **Resection cavities will get mislabelled as core.** Both are dark on T1c and both sit in the middle of abnormal tissue. Since the cavity counts as background in my setup, this should show up as false positive tumor core in post-surgery cases.

8. **The top and bottom of the tumor will be worse than the middle.** A 2D model cannot see that a faint patch continues into the next slice.

## 3. What I found

*To be written after the full training run. Each point above gets checked against these outputs:*

| Prediction | Where to look |
|---|---|
| 1, 6 | `results/metrics_test.md` and `results/metrics_test_per_case.csv` |
| 2, 3, 4 | `results/modality_ablation.csv` and `results/figures/modality_ablation.png` |
| 5, 7, 8 | the worst cases in `metrics_test_per_case.csv`, drawn with `python -m src.visualization --case <name>` |

## 4. Why this matters clinically

The aim of glioma surgery is maximal safe resection: take out as much tumor as possible without damaging areas that control movement, language or vision. An error of a few millimetres means something different depending on where it is. Missing a sliver of enhancing tumor leaves active disease behind. Drawing the core a few millimetres too wide next to motor cortex could mean a deficit for the patient.

A single Dice number hides all of that. It is the reason I report HD95 and sensitivity alongside Dice, and the reason a model like this could only ever be a starting point that a surgeon or radiologist checks, never the final word.
