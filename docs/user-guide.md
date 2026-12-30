# DIVA user guide

DIVA is a desktop app for viewing digital pathology slides, marking them up and measuring what is in them.

On a Mac, use [the Apple silicon setup](macOS.md) for installation and the guided demo. In the Windows instructions below, use Command for Ctrl, Option for Alt, and Finder for Explorer. The Mac build trains with Apple Metal and uses the CPU for ONNX inference.

To read what each analysis does and how, see [How DIVA works](how-it-works.md) (also in the **Help** menu).

## Contents

**Getting started**

1. [Install and open DIVA](#1-install-and-open-diva)
2. [A tour of the window](#2-a-tour-of-the-window)
3. [Add and open slides](#3-add-and-open-slides)
4. [Move around a slide](#4-move-around-a-slide)

**Marking up a slide**

5. [Draw annotations](#5-draw-annotations)
6. [Edit annotations](#6-edit-annotations)
7. [Find and label cells](#7-find-and-label-cells)

**Analyzing slides**

8. [Find tissue types with a model](#8-find-tissue-types-with-a-model)
9. [Classify cells with a model](#9-classify-cells-with-a-model)
10. [Explore slides with AI](#10-explore-slides-with-ai)
11. [Line up serial sections](#11-line-up-serial-sections)

**Getting your results**

12. [Look at your results](#12-look-at-your-results)
13. [Measure many slides at once](#13-measure-many-slides-at-once)
14. [Export and import](#14-export-and-import)
15. [Check on running jobs](#15-check-on-running-jobs)

**Help and reference**

16. [Ask the assistant](#16-ask-the-assistant)
17. [Back up your work](#17-back-up-your-work)
18. [If something goes wrong](#18-if-something-goes-wrong)
19. [Keyboard shortcuts](#19-keyboard-shortcuts)
20. [Words used in DIVA](#20-words-used-in-diva)

---

# Getting started

## 1. Install and open DIVA

### What you need

- Windows 10 (64-bit). DIVA hasn't been tested on Windows 11 yet.
- 2 GB of free disk space. Embeddings and aligned slides need more as you make them.
- 16 GB of memory is recommended.
- A graphics card is recommended. DIVA works without one, but the AI features are slower.

You don't need an internet connection to use DIVA, only to download it, for the training setup below, and for an online
assistant.

### Install it

1. [Download the installer](https://github.com/pathologyDIVA/DIVA-app/releases/latest) from DIVA's GitHub page: click **DIVA-Setup-….exe** under **Assets**.
2. Double-click it and follow the steps. You don't need administrator rights.
3. If Windows says it "protected your PC", click **More info**, then **Run anyway**. This appears because the installer isn't
   signed.
4. Open DIVA from the Start menu or the desktop. The first start can take up to a minute; later ones are quicker.

### One-time setup for training

Training **Area segmentation** or **Cell phenotyping** models takes one more download, about 2.6 GB. Everything else works
without it.

It requires an NVIDIA graphics card with a recent driver: 560.76 or newer, or 580 or newer for an RTX 50 card.

- **While installing DIVA:** choose **DIVA with model training**. The installer downloads it right after DIVA itself. To stop
  waiting, click **Skip, do it later**. The choice is gray if you don't have an NVIDIA card.
- **Later:** open the **Train** tab, click **Train a new model** and choose **Area segmentation** or **Cell phenotyping**. Then
  click **Download** at the top.

It needs 9 GB of free disk space while it installs. If you download it from the **Train** tab, you can keep working: the bar at
the bottom of the window shows how far it is.

### Update or remove DIVA

- **To update,** close DIVA and run the newer installer. Your work stays as it is.
- **To remove it,** open Windows **Settings > Apps**, pick **DIVA** and click **Uninstall**. This doesn't delete your slides or
  the `Documents\DIVA` folder with your work.

To run DIVA from its source code instead, see the README on its GitHub page.

## 2. A tour of the window

DIVA has three parts:

- **Left: the Database.** Your folders on top, and the slides in the selected folder below.
- **Middle: the viewer.** The slide itself. Each open slide gets a tab along the top.
- **Right: the Tools panel**, which has four tabs:

| Tab | What you do there |
| --- | --- |
| **Label** | Manage the annotations and cells on the open slide |
| **Train** | Make models, train them and run them |
| **Explore** | Find patterns in tissue with AI, and ask the assistant questions |
| **Review** | Look at the results of models and analyses you have run |

Three small toolbars float over the viewer:

- **Right edge:** drawing and selecting
- **Bottom:** panning, zooming and screenshots
- **Left edge:** what is shown on the slide, such as annotations, cells and results

Hover over any button to see what it does.

**The menus.** **File** adds slides, imports and exports. **Edit** has Undo and Redo, and whatever you can do to what
is selected (cut, copy, paste, merge and so on), the same as right-clicking it. **View** shows and hides parts of the
window. **Analysis** opens the Analyze window (Find tissue, Find nuclei, Quantify and your saved models) for the slides selected in the Database (or the open slide), and lists
every analysis run. **Jobs** shows what is running and waiting. **Help** has this guide, the keyboard shortcuts and how each analysis works.

**Need more room?** Each side panel has a small gray handle on its inner edge. Click it to hide the panel, and click
it again to bring it back.

**Dark or light.** DIVA follows Windows' own light or dark setting until you choose. The sun or moon at the top
right switches to the other theme (the tooltip says which), and **View > Theme** offers System, Light and Dark with
your choice ticked. Pick **System** to follow Windows again, including when you change its setting while DIVA runs.
It changes at once: open slides, drawings and running jobs carry on as they were. DIVA remembers your choice. Shapes
and labels drawn on the slide look the same in both themes.

## 3. Add and open slides

### Add slides

1. In the Database, click the folder you want them in. To make a new folder, click the folder button with a **+**.
2. Click the **+** next to **Slides**, or choose **File > Add slides…**.
3. Pick your files.

DIVA doesn't copy or change your slide files. It remembers where they are. If you move or rename one, open it in DIVA
and click **Locate file…** to show DIVA where it went. Your annotations and results come back with it.

### Open a slide

Double-click it in the list. To find one quickly, press **Ctrl+F** and type part of its name.

Close a slide with the **×** on its tab. **Ctrl+Shift+T** opens it again.

### Delete a slide

Deleting takes two steps, so you can change your mind:

1. **Move it to the Trash.** Select the slide and press **Delete**. Its annotations and results go with it. To get
   everything back, open the **Trash**, right-click the slide and choose **Restore**.
2. **Delete it permanently.** Open the **Trash**, select the slide and press **Delete** again. This removes it from
   DIVA along with its annotations, cells, results, labels and alignments, and can't be undone.

Your image file is never deleted. If you add it again later, it comes in as a new slide.

### Which files work

DIVA is made for brightfield slides, such as H&E and IHC. Fluorescence isn't supported.

| Format | File type |
| --- | --- |
| Aperio | `.svs` |
| Hamamatsu | `.ndpi`, `.vms`, `.vmu` |
| 3DHISTECH | `.mrxs` |
| Leica | `.scn` |
| Roche Ventana | `.bif` |
| DICOM | `.dcm` (pick any one file in the slide's folder) |
| OME-TIFF, Philips TIFF, other tiled TIFF | `.tif`, `.tiff` |

DIVA will also try to open `.vsi` (Olympus), `.czi` (Zeiss), `.isyntax` (Philips) and `.kfb` (KFBio), but we haven't
tested these with real slides yet.

## 4. Move around a slide

| To do this | Do this |
| --- | --- |
| Zoom in or out | Scroll the mouse wheel |
| Pan with any tool | Hold **Space** and move the pointer (no button needed), or drag with the right mouse button |
| Pan by dragging | With **Pan**, **Cell point** or **Polygon**, drag with the left button. With **Select**, start the drag on an empty part of the slide |
| Zoom to full scan resolution | Double-click the spot. Double-click again to see the whole slide. (Not with **Polygon**, **Brush labeler**, **Wand** or **Ruler**) |
| See the whole slide | Click **Fit slide** in the bottom toolbar |
| Zoom to an area | Click **Zoom to region** and drag a box |
| Go to a magnification | Click a preset in the bottom toolbar, or click the number, type one and press **Enter** |
| Jump to another part | Click in the overview map (top right) |

To change how the slide looks, use two buttons on the left toolbar:

- **Color profile (ICC)** corrects the colors using the scanner's profile.
- **Display histograms** adjusts brightness, contrast and gamma.

These only change what you see. Measurements and training always use the original pixels.

### Measure a distance

Pick the **Ruler** (last button on the right toolbar) and drag a line. Its length shows beside it, in µm or mm (in pixels if the slide file has no pixel size). Hold **Shift** to snap the line to 15° steps.

- Drag an end to adjust it, or the middle to move it.
- Select one and press **Delete** (or right-click it) to remove it.
- **Ctrl+Z** undoes any of it.

Measurements are saved with the slide, but they are not part of any annotation layer, so they never affect training or analysis. They show while annotations are shown, and **Export all layers** (GeoJSON) includes them as lines.

---

# Marking up a slide

## 5. Draw annotations

Annotations are kept in **layers**, for example one layer called *Tumor* and another called *Stroma*. If the slide
has no layers yet, DIVA makes one when you draw your first shape.

Pick a tool from the right toolbar:

| Tool | How to use it |
| --- | --- |
| **Rectangle** | Drag from one corner to the other. Hold **Shift** for a square |
| **Oval** | Drag from one corner to the other. Hold **Shift** for a circle |
| **Polygon** | Click each corner, then click the first corner again to close the shape |
| **Freehand** | Hold the mouse button and trace the outline. To reshape a shape, trace from its edge and back to it |
| **Wand** | Hold the mouse button and brush over the tissue you want. DIVA finds its edges for you |

To cut a piece out of a shape, hold **Alt** while you draw.

Everything saves automatically. **Ctrl+Z** undoes and **Ctrl+Y** redoes. Ctrl+Z also works outside the slide: moving a slide to the Trash, renaming or moving slides and folders, slide labels, cluster edits, changes to a model's classes, and deleting a model or an analysis result.

### Using the wand

The shape you just made stays selected, so you can keep working on it.

- **Make it bigger:** start another stroke on it.
- **Make it smaller:** brush over the part to remove while holding **Alt**.
- **Start a new shape on top of it:** press **Esc** first.
- **Make it pickier:** scroll down while brushing. Scroll up to make it take more.
- **Change the brush size:** right-click the wand button.

To use the wand on a shape you drew earlier, select the shape first.

### Working with layers

In the **Label** tab, the dropdown picks the layer you are drawing in. The **⋯** button next to it lets you add,
rename, recolor, hide, delete or export layers.

The table below lists each shape in the layer with its **area** and **perimeter** (the outline length, holes included), in µm² and µm. Click a heading to sort by it.

To see more about each shape, click the columns button above the table (or right-click a heading) and tick what you want. You can also untick area or perimeter. The choices are:

| Column | What it is |
| --- | --- |
| Circularity | 1 for a circle, less for ragged or long shapes |
| Solidity | Area divided by the area of the shape's convex hull (its outline pulled tight): less for notched or branched shapes |
| Aspect ratio | Length divided by width |
| Length, Width | The long and short sides of the smallest rectangle that holds the shape |
| Max Feret diameter | The longest distance across the shape |
| Equivalent diameter | The diameter of a circle with the same area |
| Holes | How many holes the shape has |
| Centroid X, Y | The shape's center, from the slide's top-left corner |

The table scrolls sideways when there are more columns than fit. Your choice is kept for all slides and the next time you start DIVA.

## 6. Edit annotations

Choose the **Select** tool first.

| To do this | Do this |
| --- | --- |
| Select a shape | Click it |
| Select several | **Shift**-click them, or draw a loop around them with **Lasso select** |
| Select everything in the layer | **Ctrl+A** |
| Move a shape | Click it to select it, then drag it |
| Move a cell dot | Drag it |
| Make a shape bigger or smaller all round | **Ctrl+=** or **Ctrl+-** |
| Copy and paste | **Ctrl+C**, then **Ctrl+V** |
| Duplicate | **Ctrl+D** |
| Merge shapes into one | Select them, then **Edit > Merge N into one annotation** (or right-click) |
| Move shapes to another layer | **Edit > Move to layer** (or right-click) |
| Delete | **Delete** |

**Ctrl+A** picks up whatever kind you selected last: the layer's shapes, the slide's cells or the measurements.

Everything here is also in the **Edit** menu and in the right-click menu, with its shortcut shown.

## 7. Find and label cells

DIVA marks each cell with a dot at the center of its nucleus.

### Find nuclei automatically

1. Open a slide.
2. Right-click the slide in the Database and choose **Analyze…** (or use **Analysis > Analyze…**). Pick **Find nuclei**
   and click **Next…**.
3. Under **Where**, choose the **Entire slide**, the **Current field of view** (only what is on screen) or an
   annotation layer.
4. Under **Detail**, **Standard** is the usual choice. **Fine** finds more small, crowded nuclei, but also makes more
   false finds and takes about twice as long.
5. To thin out doubled dots, raise **Min. distance**: of two nuclei closer together than this, only the likelier one
   is kept. Leave it **Off** if you don't need it.
6. Click **Find nuclei** and wait for it to finish. The dots appear in the **Label** tab as a new class, such as
   *Nuclei 22*. DIVA remembers your **Detail** and **Min. distance** for next time.

Try the field of view first. It is much quicker, and you can see whether the result looks right.

### Add, move and remove cells

- **Add one:** pick a class in the **Label** tab (or make one with **Add class**), choose the **Cell point** tool and
  click the nucleus.
- **Select one:** click its dot, with **Cell point** or **Select**. Clicking right beside a dot with **Cell point**
  places a new one.
- **Move one:** drag it with **Select**. If you have several things selected, they move together.
- **Remove:** select, then press **Delete**.

### Work with cells you already have

Select cells by clicking one, or draw around several with the **Lasso**. Then right-click to **copy**, **paste**, **duplicate**, **merge** them into one, **move them to another class** or **delete** them. Ctrl+C, Ctrl+V, Ctrl+D and Delete work too, and Ctrl+Z undoes any of it.

### Manage cell classes

The **Label** tab lists each cell class with its number of cells. Click the eye to hide or show one. Right-click a
class to:

- rename it (or double-click it, or press **F2**) or change its color
- select its cells on the slide
- delete its cells, delete the class with its cells, or delete all classes and cells

To merge or delete several classes at once, **Ctrl**-click or **Shift**-click them and then right-click. **Ctrl+A** in
the list selects every class and every cell shown. **Ctrl+Z** undoes a deletion or a merge.

Each **Find nuclei** run gets a class of its own. Where a new run covers an earlier one, DIVA hides the earlier run's
class so you don't see two sets of dots. A hidden run is not counted or used for training; click its eye to bring it
back.

### Label the type of each cell

1. In the **Label** tab, click **Add class** and name it, for example *Lymphocyte*.
2. Select that class in the list.
3. Choose the **Brush labeler** and paint over the dots of that type.

---

# Analyzing slides

## 8. Find tissue types with a model

An **area model** learns from your annotations and then finds the same kinds of tissue elsewhere, for example tumor
and stroma. There are two kinds:

| Kind | Best for | Training time | Needs the one-time setup? |
| --- | --- | --- | --- |
| **Area classifier** | A quick first try. It labels small squares of tissue | Seconds | No |
| **Area segmentation** | More precise edges. It labels every pixel | Minutes or longer | [Yes](#one-time-setup-for-training) |

1. **Draw examples.** Make one layer per tissue type and annotate some examples in each. You need at least two types.
   You don't have to annotate everything: unannotated areas are ignored.
2. **Make the model.** Open the **Train** tab, click **Train a new model** and pick the kind. The tab then shows only that
   model, with its steps from top to bottom.
3. **Add your tissue types.** Under **1 Classes**, click **+** and choose your layers.
4. **Check the slides.** DIVA lists the slides with your examples under **2 Slides**. Untick any it shouldn't learn from.
5. **Train it.** Under **3 Train**, click **Start training**. If it's gray, the lines below it say what is still missing. Turn on
   **Live Preview** (**Ctrl+L**) to watch what it finds as it learns. **Area segmentation** keeps training, holding on to its
   best version, until you click **Stop**. The circle on the graph marks the version DIVA saves, and the line below says when
   it was reached and its validation loss.
6. **Correct it.** Where it gets things wrong, draw more examples there. **Continue training** carries on from where
   it stopped; **Train again** starts over.
7. **Run it.** Open a slide. Under **4 Run**, which appears once training starts, choose **Slide**, **View** (the part you see)
   or **Layer** (inside one of your annotation layers), then click the run button. For a view, tick **Add an annotation of this
   view** if you want its outline drawn on the active layer.

Click a step's title to fold or open it. When you open a trained model, the steps you've finished are already folded.

**Validation** decides what DIVA keeps back to test the model: **Areas** holds back part of each slide, and **Slides** holds back
entire slides. **Slides** is the more honest test if you have examples on several.

To run it on many slides, select them in the Database, right-click and choose **Analyze N slides…**, then the model. Any
saved model can be run this way, not only the open one; **Analysis > Analyze…** opens the same window. Models that aren't
trained yet are grayed out.

**Open and manage saved models.** Models save themselves. Click **Back** at the top of a model, then **Open a model…**. The
**Models** window lists them all; pick a type on the left to narrow the list, or search. Double-click a model
to open it. Right-click to rename, duplicate or delete it. To clear out several, select them with Ctrl or Shift and
press **Delete**; **Ctrl+Z** brings them back.

**Always test a model on slides it didn't learn from.** A model can look very good on its own training slides and
still be wrong on new ones.

### Just find the tissue

To outline the tissue and measure its area, without making a model:

1. Right-click a slide (or select several) and choose **Analyze…**.
2. Pick **Find tissue** and click **Run**.
3. The result, with its area, is in the **Review** tab. Click **Make layers…** to turn it into an annotation layer.

It tells tissue from glass by color, so check the outline, especially on faint slides.

## 9. Classify cells with a model

A **cell phenotyping** model learns to tell cell types apart. Training it needs the
[one-time setup](#one-time-setup-for-training).

1. **Label examples.** [Find the nuclei and paint at least two classes](#7-find-and-label-cells). DIVA will train with
   as few as two cells in a class, but a useful model needs many more. Label cells from several areas and several
   slides, using the same class names on each, and include the hard ones. For a new kind of slide (another tissue or
   stain), label some cells on it too: every slide counts equally in training, so even a few dozen help a lot.
2. **Make the model.** Open the **Train** tab, click **Train a new model** and choose **Cell phenotyping**.
3. **Add your cell types.** Under **1 Classes**, click **+** and choose your painted classes.
4. **Choose how to test it.** Under **Validation**, **Areas** holds back part of each slide and **Slides** holds back entire
   slides. **Slides** is the more honest test if you have labels on several.
5. **Train it.** Click **Start training**. It keeps the best version so far;
   click **Stop** when the score no longer improves. **Continue training** carries on later; **Train again** starts
   over.
6. **Run it.** Open a slide. Under **4 Run**, choose **Slide**, **View** or **Layer**, then click the **Classify nuclei** button.
   DIVA finds the nuclei first if it needs to, with the **Nucleus detail** you choose there.
7. **Keep the result.** To put the predicted classes on the slide as dots, click **Add to Cells** in the **Review**
   tab. They arrive as **new classes**, named after the model's (with the run's number if that name already has cells).
   Your own dots and labels are not changed, so hide a class if you see two sets of dots. Predictions are never used
   as training labels.

If the model has two classes, you also choose the **Positive class** and get a **Called from** slider. Raise it if the model calls too many cells
positive, and lower it if it misses too many.

## 10. Explore slides with AI

The **Explore** tab finds patterns in tissue without you drawing examples of everything first. It works from
**embeddings**: a description of what each small patch of tissue looks like, made by a pathology AI model.

**Make the embeddings first.** Open **Create embeddings** and click **Create for open slide**, or **Choose slides…**
for several at once. A typical slide takes a few minutes with a graphics card, and longer without one.

Then try any of these:

| Question | Tool | How to use it |
| --- | --- | --- |
| Which parts of this slide look alike? | **PCA feature map** | Click **Run**. Similar tissue gets similar colors |
| What groups of tissue are there? | **K-means clustering** | Choose how many groups and click **Run**. Right-click a group to rename it, merge it or see examples |
| Where else is there tissue like this? | **Morphology search** | Click **Pick example**, then click the tissue. Brighter means more alike. To search other slides, choose them under **Search in** and click **Score slides** |
| What tissue sets two groups of slides apart? | **MIL classifier** | Use **Labels…** to put each slide in a group, such as *responder* or *non-responder*. Click **Train**, then **Classify** |

Saved clusterings and MIL classifiers also appear in the **Analyze…** window, so you can run them on other slides.

The MIL classifier will train with two slides in each group, but don't trust it until you have 10 or more in each.
It says **Inconclusive** when it isn't sure about a slide.

## 11. Line up serial sections

If you have several sections from the same block, say an H&E and two IHC stains, DIVA can line them up. DICOM slides
can be aligned too.

1. Select two or more slides in the Database, right-click, choose **Registrations…**, then **New registration…**. With
   one slide selected, DIVA asks which others to align it with.
2. Pick the **Reference** (the slide the others will be lined up to) and click **Align**.
3. Wait. A report opens when it's done, showing how far off each slide still is, in µm. For comparison, a nucleus is
   about 10 µm across.

Once they are aligned, you can:

- **View them side by side**, panning and zooming together: right-click one and choose **Open registered slides**.
- **Save lined-up copies**: right-click one, choose **Registrations…**, then **Export aligned images…**.
- **See how well they match**: right-click one, choose **Registrations…**, then **Report**.
- **Copy annotations across**: in the **Label** tab, open the layer's **⋯** menu and choose **Copy layer to aligned
  slides**.

---

# Getting your results

## 12. Look at your results

When you find tissue or nuclei, run a model or run an Explore analysis, the result is saved as a **run**. (A morphology search
heat map is the exception: click **Keep** to save it.)

Open the **Review** tab to see the runs for the open slide.

- Click a run to show it on the slide.
- **Summary** has the totals, and **Objects** lists what was found. For areas, the table has all the shape numbers listed under [Working with layers](#working-with-layers) (size, perimeter, circularity and so on). It scrolls sideways and down, and you can sort by any column.
- **Export CSV…** saves the numbers for Excel or another program.
- **Make layers…** turns areas into annotations you can edit.
- **Add to Cells** turns nuclei or classified cells into dots you can edit, in classes of their own. **Find nuclei**
  adds its dots by itself; use the button to get them back after deleting them.
- To delete a run, select it and click the bin next to **Runs** (or press **Delete**). **Ctrl+Z** brings it back.

A run itself never changes. To correct one, turn it into layers or cells and edit those.

## 13. Measure many slides at once

**Quantify** makes one table of measurements, with a row for each slide and region.

1. Run your models on the slides first. Quantify only uses results that already exist.
2. Select the slides in the Database, right-click and choose **Analyze N slides…**, pick **Quantify** and click
   **Next…**.
3. Under **Regions**, choose where to measure: the whole tissue, any of your annotation layers, or both.
4. Under **Measure**, choose what to measure, such as area classes, nuclei or cells by class.
5. Click **Quantify**. When it finishes, a table opens.
6. Click **Export CSV…** to save it.

If a slide hasn't had one of the analyses you picked, those columns are left empty for that slide.

### Measure around the tumor edge

You need the tumor outlined as an annotation layer, and the cells you care about on the slide.

1. Open **Quantify** as above, and tick **Cells by class** (or pick a phenotype run).
2. Under **Regions**, tick the tumor layer. **Split by edge** appears under it.
3. Set **Split by edge** to one of these:
   - **Margin and core** measures a band either side of the edge (500 µm unless you change it), and everything deeper inside.
   - **Bands** measures in steps from the edge, inside and outside (every 50 µm, out to 500 µm, unless you change it).
4. Click **Quantify**. Each band gets its own row, with its area and the cells in it per mm².
5. To check a row, double-click it. DIVA opens the slide with that band outlined. Press **Esc** to remove the outline.

In the exported CSV, **From µm** and **To µm** give each band's distance from the edge. Inside the tumor is negative.

### Measure how close cell types are

Tick **Cells by class** (or pick a phenotype run). **Neighbors** appears under it. Set it to a cell class, such as tumor cells. For every other class, the table gets two columns: the median distance to the nearest cell of that class, and the percentage of cells that have one within the distance you set (20 µm unless you change it). It works together with bands, so you get these numbers for each band too.

### Good to know

- Distances come from the pixel size in each slide's file, so 500 µm is 500 µm at any scan magnification. A slide with no pixel size gets no spatial measurements, and the table tells you.
- Bands count tissue only, not glass. A stretch of the outline with no tissue beyond it, such as a cut edge, is not treated as tumor edge.
- Tissue is found at 8 µm per pixel, so band areas along ragged tissue edges can be a few percent off.
- If a model drew the tumor outline, tidy it up first. The bands follow the outline, mistakes included.
- Cells right at the edge of the tissue can show long neighbor distances, because their neighbors may have been cut away.

## 14. Export and import

| To export | Do this | You get |
| --- | --- | --- |
| Annotations | **Label** tab, **⋯** menu, **Export layer…** or **Export all layers…** | A GeoJSON file, which QuPath can import |
| The results of one run | **Review** tab, **Export CSV…** | A CSV file |
| Measurements for many slides | **Export CSV…** in the Quantify table | A CSV file |
| Lined-up slides | Right-click an aligned slide, **Registrations…**, **Export aligned images…** | OME-TIFF files |
| A picture of what's on screen | The screenshot button in the bottom toolbar | A PNG, in `Documents\DIVA\screenshots` |

To import:

- **Annotations** from DIVA or QuPath (a GeoJSON file): open the slide, then choose **File > Import annotations…**. See [Moving between QuPath and DIVA](#moving-between-qupath-and-diva).

Can't remember where you saved something? **File > Export > Export history…** lists everything you have exported and where it went.

### Moving between QuPath and DIVA

One GeoJSON file holds one slide's annotations. DIVA doesn't open QuPath projects, so export each slide.

- **From QuPath:** open the slide, choose **File > Object data… > Export as GeoJSON**, then import the file in DIVA with **File > Import annotations…**.
- **To QuPath:** export the layers from DIVA, then drag the file onto the same slide in QuPath.

| In QuPath | In DIVA |
| --- | --- |
| An annotation's class | A layer with the same name and color. Annotations without a class go into a layer called **Annotation** |
| Cells, small detections and points | Cell dots, in classes with the same names |
| Lines | Left out. DIVA's measurements do arrive in QuPath, as lines |

Object names, cell outlines and QuPath's measurements aren't imported, and cell dots aren't part of DIVA's GeoJSON export.

## 15. Check on running jobs

Slow tasks, such as running a model or making embeddings, wait in a queue and run one at a time. You can keep working
while they run. Training is separate and doesn't go in the queue.

- Press **Ctrl+J** to see what is running and what is waiting.
- In the Jobs window, you can cancel a job or change the order.
- If you close DIVA before the jobs finish, it offers to run them again next time.

---

# Help and reference

## 16. Ask the assistant

At the top of the **Explore** tab is a chat that answers questions about how to use DIVA. It can't change anything.

To set it up:

1. Open **Edit > Preferences** and find **LLM assistant**.
2. Choose a provider: Claude, OpenAI, Google Gemini or Mistral. For a server of your own, choose **Custom** and enter
   its address.
3. Paste in your API key and enter the model you want to use. Online providers usually charge for this. Your key is
   stored in Windows Credential Manager.

With an online provider, what you type is sent to that company. Two options send more, and both are off unless you
turn them on:

- **Include database** sends a summary of your library, including slide names and labels.
- **Attach view** sends a picture of what is in the viewer.

LLMs can make mistakes, so check their answers.

## 17. Back up your work

Your work is saved on your computer, in `Documents\DIVA`. To back it up, close DIVA and copy that whole folder
somewhere safe. **Your slide files aren't in it**, so back those up separately.

Can't find the folder? Choose **Help > Open log folder**: it opens a folder inside it. If Windows keeps your Documents in
OneDrive, look in `C:\Users\your name\Documents\DIVA`.

If you're curious what's in the folder:

| Folder or file | What's in it |
| --- | --- |
| `annotations.sqlite` | Your library, annotations, cells, results and trained models. **This is the important one** |
| `embeddings\` | Embeddings. Large, but DIVA can make them again |
| `screenshots\` | Pictures you saved with the screenshot button |
| `logs\` | Records of each session, for working out problems |

## 18. If something goes wrong

| Problem | What to try |
| --- | --- |
| Windows blocks the installer | Click **More info**, then **Run anyway**. If that isn't offered, your organization may block unsigned apps: ask your IT department |
| DIVA won't open | Restart the computer and try again. If that doesn't help, run the installer again. Your work is kept |
| A slide won't open | If you moved or renamed the file, click **Locate file…** when DIVA asks. Some slides are more than one file: an `.mrxs` needs the folder of the same name, and a DICOM slide needs every file in its folder |
| The slide is blurry for a moment | This is normal while it loads, especially from a hard disk |
| A button is grayed out | Hover over it. The tooltip usually says why |
| I can't zoom | Live Preview locks the zoom. Turn it off with **Ctrl+L** |
| Holding **Space** doesn't pan on a laptop | The touchpad may be ignoring you while a key is down. In Windows **Settings > Devices > Touchpad**, set the sensitivity to **Most sensitive**, or drag with the mouse button instead |
| **Cell point** places nothing | Pick a cell class in the **Label** tab first |
| I deleted an annotation | Press **Ctrl+Z** |
| I deleted a slide from the list | Open the **Trash** at the bottom of the Database, right-click the slide and choose **Restore** |
| A model won't train | The line under **Start training** says why. **Area segmentation** and **Cell phenotyping** need the [one-time setup](#one-time-setup-for-training) |
| A red message appeared | Choose **Help > Copy this session's log** and paste it into your bug report. Read it first: it includes slide and folder names |

## 19. Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| **Ctrl+Z** | Undo |
| **Ctrl+Y** or **Ctrl+Shift+Z** | Redo |
| **Space** + move the pointer | Pan |
| Double-click the slide | Full scan resolution, or back to the whole slide |
| **Ctrl+A** | Select all of what you selected last: shapes in the layer, cells or measurements |
| **Ctrl+C** / **Ctrl+X** / **Ctrl+V** | Copy / cut / paste shapes and cells |
| **Ctrl+D** | Duplicate shapes and cells |
| **F2** | Rename the selected cell class |
| **Ctrl+=** / **Ctrl+-** | Make selected shapes bigger / smaller |
| **Delete** | Delete the selection |
| **Alt** while drawing | Cut out instead of adding |
| **Esc** | Cancel or deselect |
| **Ctrl+F** | Search for a slide |
| **Ctrl+W** | Close the slide |
| **Ctrl+Shift+T** | Reopen the last closed slide |
| **Ctrl+L** | Live Preview on or off |
| **Ctrl+J** | Show jobs |
| **Ctrl+[** | Show or hide the Database |
| **Ctrl+]** | Show or hide the Tools panel |
| **Ctrl+\\** | Show or hide the viewer's toolbars |

## 20. Words used in DIVA

| Word | Meaning |
| --- | --- |
| **Annotation** | A shape you draw on a slide |
| **Layer** | A named group of annotations, such as *Tumor* |
| **Class** | A type of tissue or cell that a model can recognize |
| **Model** | Something that looks at a slide and labels what it sees |
| **Training** | Teaching a model from examples you labeled |
| **Run** | The saved result of using a model or analysis on a slide |
| **Embedding** | A list of numbers describing what a patch of tissue looks like |
| **Phenotype** | The type of a cell |
| **IHC** | Immunohistochemistry: staining tissue for a specific protein |
| **Registration** | A saved line-up of serial sections |
| **Field of view** | The part of the slide currently on your screen |
