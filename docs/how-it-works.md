# How DIVA works

What DIVA does behind its buttons, for anyone who wants to check a method or describe it in a paper. To learn how to use
DIVA, see the [user guide](user-guide.md).

- [Reading slides](#reading-slides)
- [Drawing with the wand](#drawing-with-the-wand)
- [Finding tissue](#finding-tissue)
- [Finding nuclei](#finding-nuclei)
- [Area models](#area-models)
- [Cell phenotyping](#cell-phenotyping)
- [Embeddings](#embeddings)
- [Aligning slides](#aligning-slides)
- [Quantify](#quantify)
- [What leaves your computer](#what-leaves-your-computer)
- [Papers to cite](#papers-to-cite)

## Reading slides

- DIVA reads SVS, NDPI, DICOM and OME-TIFF tiles with its own readers. [lamelle](https://github.com/AzAvalon/lamelle) reads
  the other formats, and [OpenSlide](https://openslide.org) is the fallback.
- **Magnification** is relative to the slide's full-resolution pixels. DIVA uses the value in the file. Without one, it is
  10 divided by the pixel size in µm, so 0.25 µm per pixel is 40x. If the two disagree by more than 1.5 times, as in a
  resized image, the pixel size wins.
- **Color profiles and display levels only change what you see.** Training, analysis and exports always read the stored
  pixels.

## Drawing with the wand

1. The brush samples the colors and the local look (average color and its variation) of the tissue under it.
2. The selection grows through connected tissue that looks alike. It stops at glass and at strong edges the brush didn't
   cross.
3. The outline comes from closed-form matting (Levin et al. 2008), which gives each pixel at the edge its share of the
   selected tissue.

The wand works on the slide as displayed, so zoom in for finer outlines.

## Finding tissue

DIVA looks at the slide at 8 µm per pixel. A pixel is tissue when it is clearly more colored (saturated) than the slide's
glass, which it takes from the brightest 5 % of the scan. Pieces under 0.05 mm² are dropped and very small holes are filled.

Very pale tissue and fat with thin walls can be missed, and colored pen marks can be taken for tissue. You can use one class
of your own area model instead, for example to leave out folds.

**Find tissue**, **Quantify**, embeddings and nucleus detection all use this.

## Finding nuclei

DIVA uses [InstanSeg](https://github.com/instanseg/instanseg)'s `brightfield_nuclei` model, for H&E and IHC. It keeps the
center of each nucleus as a dot, not its outline.

- **Standard** reads the slide at 0.5 µm per pixel, which InstanSeg was made for.
- **Fine** reads it at 0.35 µm per pixel. On one test slide with small, crowded nuclei (898 cells), it found 87 % of them
  against 57 % for Standard, with more false finds (11 % against 2 %). Try both on your own slides.
- **Min. distance** is a step after the model: of two nuclei closer than this, only the likelier one is kept.

## Area models

Both kinds learn from your annotation layers. Areas you didn't annotate are ignored. DIVA reads the slide at the model's
resolution (1, 2, 4 or 8 µm per pixel).

- **Area classifier:** a small ready-made network (the first stages of a ConvNeXt trained on ImageNet) describes every square
  of 4 × 4 pixels with 104 numbers. A logistic regression learns your classes from those numbers. Only the regression is
  trained, so it takes seconds on any computer.
- **Area segmentation:** the same network's features, and the image itself, go into a small U-Net-style network that labels
  every pixel. This network is trained on your annotations with PyTorch on an NVIDIA card.

**Checking the model.** DIVA keeps back part of your annotations (20 % unless you change it) and never trains on them. The
score is how well the model does on that part. **Areas** keeps back parts of every slide, with a gap between them and the
training areas. **Slides** keeps back entire slides, which tells you more about new slides. Neither replaces a test on
slides the model has never seen.

Area segmentation trains until you press **Stop** and saves the version with the lowest validation loss. The area
classifier keeps its last fit, the one that has seen the most. A circle on the graph marks the saved model.

On Windows, area models run in a separate helper program, so a graphics driver crash can't close DIVA. The helper stays open
for five minutes after a run, which makes the next run start faster.

## Cell phenotyping

For each nucleus, a small neural network looks at a 57 × 57 pixel picture (28.5 µm wide, at 0.5 µm per pixel) around its
center and gives the probability of each class.

- It trains on the cells you labeled by hand: up to 20,000, spread over the classes. Every slide counts equally, however many
  labels it has.
- During training the pictures are turned, flipped and slightly recolored, because stains and scanners differ.
- It is checked on cells kept back, as for area models, and saves the version with the lowest validation loss.
- With two classes, **Called from** sets how sure it must be to call the positive one.

## Embeddings

DIVA describes tissue with [DistillPath-IS16-HOpt0](https://huggingface.co/RamonK/DistillPath-IS16-HOpt0), a pathology model
trained on 6,000 H&E slides from TCGA. Each patch of 16 × 16 pixels becomes 384 numbers.

- **Coarse** reads the slide at 1 µm per pixel (a patch is 16 µm wide). **Fine** reads it at 0.25 µm per pixel (4 µm).
- The model sees 224 × 224 pixels at a time, so each patch's numbers also reflect the tissue around it. Neighboring tiles
  overlap and are blended, so the maps show no tile grid.
- A patch is used when at least half of it is tissue.

Everything below works on the saved embeddings, on the processor.

**PCA feature map.** The 384 numbers are reduced to three, shown as red, green and blue. Tissue with similar colors looks
alike to the model. The colors have no fixed meaning, and with more than one slide they are shared between them.

**K-means clustering.** Patches are reduced to 32 numbers with PCA and grouped into the number of clusters you choose. With
several slides, a cluster means the same tissue on each. **Even out stain differences** removes each slide's own average
first.

**Morphology search.** Each patch is compared with your example (cosine similarity, each slide's average removed). A slide's
score is the average of its 20 best patches.

**MIL classifier.** Multiple-instance learning finds tissue that sets groups of slides apart, using only one label per slide.

1. About 2,000 patches from each slide take their slide's label.
2. They are reduced to 32 numbers with PCA, and a logistic regression learns to tell the labels apart. Each patch is scored on
   its own.
3. A patch is highlighted only when it scores higher than 99 % of the other groups' patches. The rest stays gray.
4. A slide is called when at least 2 % of its tissue is highlighted for one group, and at least twice as much as for any
   other. Otherwise the result is **Inconclusive**.

The cut-off and the reported AUC come from 5-fold cross-validation: every slide is scored by a model that didn't see it. If you
fill in **Patient**, a patient's slides stay together.

Good to know:

- The highlighted tissue is what the model linked to a group. It isn't proof of a biological difference: stain, scanner and
  hospital can differ between groups too.
- It needs enough slides. With fewer than 10 per group, treat the score as a rough guide.
- A slide the model was trained on gets an optimistic result.

As an example, on 20 TCGA lung cancer slides (10 adenocarcinoma, 10 squamous cell carcinoma), cross-validated, it called 12 on
average: 10.2 right and 1.8 wrong. The method's settings were chosen on these same slides, so expect a little less on others.

## Aligning slides

DIVA uses [VALIS](https://github.com/MathOnco/valis) (with [some changes](../tools/valis/README.md)). It matches features
between the slides (DISK and LightGlue) to move and turn them, then bends them to fit.

**The error in the report is measured separately.** DIVA takes about 60 patches of tissue, 256 µm wide, and measures how far
each one still is from its match on the other slide. The alignment never saw these patches. The report gives the median and the
value 90 % of the patches stay under.

- **Side by side** follows the alignment exactly at the center of the view. Toward the edges it can be off by a few µm.
- **Export aligned images** bends the whole slide, and writes a pyramid OME-TIFF (JPEG, quality 90).
- **Copied annotations** are moved point by point through the alignment.

## Quantify

Each row is one slide and one region. All sizes come from the pixel size in the slide's file. Without one, you only get counts.

- **Whole tissue** is what [Find tissue](#finding-tissue) finds. Other regions are your annotation layers.
- For each slide, the newest run of the analysis you pick is used. The table names the run, so you can trace every number.
- A slide without that run gets empty cells, never 0.
- If a run covers only a field of view, densities are per mm² of the part that was analyzed.

**Split by edge** measures in bands along a layer's outline, in µm. Bands count tissue only. Where the outline meets glass, such
as a cut edge, it isn't treated as an edge. **Neighbors** gives the median distance from each cell to the nearest cell of the
class you pick, and the share that have one within a set distance.

## What leaves your computer

DIVA has no account and no telemetry. Slides, annotations and results stay on your computer. It only uses the internet for:

- **The assistant,** if you set one up. It sends your question and DIVA's documentation to the provider you chose. It sends a
  summary of your library or a picture of the view only if you turn that on.
- **The one-time training setup,** when you tick it in the installer or click **Download** in the **Train** tab.
- **Models,** the first time you need them, if you run DIVA from its source code. The installed DIVA already has them.

## Papers to cite

If you publish results made with one of these, please cite its authors:

- **Finding nuclei:** Goldsborough et al. (2024). [InstanSeg](https://arxiv.org/abs/2408.15954).
- **Embeddings:** Kaspar, Ignatov and Boeva (2026). [DistillPath](https://arxiv.org/abs/2608.17872).
- **Aligning slides:** Gatenbee et al. (2023).
  [Virtual alignment of pathology image series for multi-gigapixel whole slide images](https://doi.org/10.1038/s41467-023-40218-9).

The [third-party notices](../THIRD_PARTY_NOTICES.md) list everything DIVA is built on.
