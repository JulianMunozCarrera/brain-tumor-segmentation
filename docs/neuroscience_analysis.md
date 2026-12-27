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

Scores are from the from-scratch U-Net on the 35 test scans.

| # | Prediction | Result |
|---|---|---|
| 1 | WT highest, ET lowest | Half right. WT was highest (0.870), but **TC was lowest (0.748)**, not ET (0.781) |
| 2 | Hiding T1c wrecks ET, barely touches WT | Right. ET 0.781 to 0.178, WT 0.870 to 0.835 |
| 3 | Hiding FLAIR hurts WT most, but less than T1c hurts ET | First part right, second part wrong. WT fell from 0.870 to 0.175, the biggest drop of all |
| 4 | Plain T1 matters least | Wrong. T2 mattered least |
| 5 | HD95 worse for WT than its Dice suggests | Not supported. WT had the best mean HD95 (14.1 mm) |
| 6 | ET mean well below ET median | Right. Mean 0.781, median 0.887 |
| 7 | Resection cavities mislabelled as core | Not checked yet |
| 8 | Top and bottom of the tumor worse than the middle | Not checked yet |

**T1c and enhancing tumor.** This was the check I cared about most. Enhancement is contrast leaking through a broken blood-brain barrier, and only T1c shows it. Taking T1c away nearly wiped out ET, so the model is reading the contrast and not some shortcut. TC fell with it (0.748 to 0.189), which makes sense because most of the core boundary is the enhancing rim.

**FLAIR and whole tumor.** I expected T2 to cover for a missing FLAIR, since both show water. It did not. On T2, CSF is as bright as swelling, so the ventricles and the swelling are hard to tell apart. FLAIR darkens the CSF, and the model seems to have leaned on that almost completely.

**T2 was a surprise.** Hiding T2 made TC and ET slightly better (0.748 to 0.816, and 0.781 to 0.823). I would not read this as "T2 is useless". WT still got worse without it, and on 35 scans a couple of cases changing could explain the gain. The proper test is to retrain without T2 and compare.

One caution about this whole experiment: it shows what *this* model relies on, not what information each scan contains. The model never saw a missing scan in training, so it had no chance to learn to cope.

**Why TC and not ET came last.** TC includes the non enhancing core, which is dark on T1c and has no single scan that makes it stand out. It could also be prediction 7, cavities being called core. I have to look at the worst cases to know.

**A few bad scans, not a general weakness.** For all three regions the median is well above the mean. The mean HD95 for TC is 48 mm but the median is 3.5 mm. When a region is missed completely HD95 gets a fixed 373 mm penalty, so a few total misses would be enough to cause that.

**Grad-CAM.** In most of the examples the heat sits on the tumor. In some it also lights up the empty background beside the head, which cannot be evidence of anything. In one slice with no core or enhancing tumor, the TC and ET maps point at random places, because there is nothing to explain there. The maps are coarse (12 x 12 pixels stretched to full size), so I treat them as a rough picture only.

**Next:** draw the worst TC scans from `metrics_test_per_case.csv` with `python -m src.visualization --case <name>` and check predictions 7 and 8.

## 4. Why this matters clinically

The aim of glioma surgery is maximal safe resection: take out as much tumor as possible without damaging areas that control movement, language or vision. An error of a few millimetres means something different depending on where it is. Missing a sliver of enhancing tumor leaves active disease behind. Drawing the core a few millimetres too wide next to motor cortex could mean a deficit for the patient.

A single Dice number hides all of that. It is the reason I report HD95 and sensitivity alongside Dice, and the reason a model like this could only ever be a starting point that a surgeon or radiologist checks, never the final word.
