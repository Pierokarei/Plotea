# Plotea

[Français](README.md) · **English**

[![Tests](https://github.com/Pierokarei/Plotea/actions/workflows/tests.yml/badge.svg)](https://github.com/Pierokarei/Plotea/actions/workflows/tests.yml)

Publication-quality scientific figures, free and open source: an open
alternative to GraphPad Prism. PyQt6 interface, matplotlib engine, SciPy
statistics.

The test suite runs on every commit on **Linux, macOS and Windows**, with
Python 3.11 and 3.13. Every release ships a standalone application for all
three systems, built and tested automatically; the Windows and Mac ones have
been run on a real machine, the Linux one not yet.

![Plotea](docs/screenshot.png)

![Composite figure](docs/screenshot_panel.png)

### Language / Langue

The interface is available in **French** and **English**. On first launch,
Plotea follows the system language (French on a French system, English
otherwise). You can change it at any time under **View → Langue / Language**.

Translations are plain JSON files in `plotea/locales`, keyed by the French
text, so adding a language takes no Python code at all.
`python tools/i18n_keys.py` lists what is missing, and the test suite rejects
any interface text that has no translation.

---

## What Plotea does

| | |
|---|---|
| **Import** | CSV, TSV, TXT (separator and decimal mark detected), multi-sheet Excel `.xlsx` / `.xlsm` / `.xls`, paste from Excel, **GraphPad Prism `.pzfx` files** |
| **Plot types** | line, scatter, histogram, box plot, violin plot, bars with error bars (simple, and grouped with two factors), **Kaplan-Meier survival curves**, **contingency tables** (bars stacked in percentages or counts), **paired before-after** (one line per subject), **Bland-Altman** (agreement of two measurement methods), **heat maps** (values, z-scores, correlation matrix, hierarchical clustering), **ROC curves** (DeLong's area under the curve, optimal cut-off, markers compared), **volcano** (one test per row: genes, proteins), **parts of a whole** (pie, ring or stacked bar, comparison with an expected distribution) |
| **Themes** | Nature, Science, Cell, PNAS, Minimal, Grayscale: typography, column width and palette that follow each journal's author guidelines |
| **Export** | SVG, PDF, EPS (vector, editable text) · PNG, TIFF, JPEG up to 1200 dpi (600 dpi by default) |
| **Statistics** | Student's / Welch's / paired t-test, Mann-Whitney, Wilcoxon, **Welch or Brown-Forsythe ANOVA + Games-Howell or Dunnett T3**, ANOVA + Tukey, Kruskal-Wallis, **Dunnett vs control**, **repeated-measures ANOVA** (with Greenhouse-Geisser correction), **mixed model** when measurements are missing (REML, Kenward-Roger, one or two factors), **nested model** for several cells or wells per subject, **Friedman + Dunn** (exact p for small samples), **multiple tests** (one per row: Welch's, Student's or paired t, Mann-Whitney), **log-rank** and **Cox regression** (hazard ratios, proportional hazards checked) on survival curves, **Fisher's exact test and chi-square** (with or without Yates' correction) on contingency tables, with odds ratio, relative risk and Cramér's V; Bonferroni / Šidák / Holm / Holm-Šidák / FDR corrections; **Pearson or Spearman correlation** with its 95 % CI; **outlier detection (Grubbs or ROUT)**; automatic significance bars, including on bars grouped by two factors |
| **Fits** | linear, polynomial, exponential, logarithmic, power, Michaelis-Menten, Hill 4PL and **asymmetric 5PL** (dose-response), Gaussian, sigmoid, fitted to every replicate as Prism does, with R², standard errors and a 95 % confidence band; **1/Y or 1/Y² weighting**; **curve comparison** with Prism's F test ("does A's EC50 differ from B's?", or one curve for all series); **standard curve assays** (ELISA, Bradford, qPCR): concentration of unknown samples with a 95 % CI, replicates averaged, dilution factor, no extrapolation beyond the standards; **area under the curve** (trapezoidal rule, baseline Y = 0, first value or a fixed value, Bailer's standard error) with one area per subject and groups compared in one click |
| **Composite figures** | several plots on one figure, grid of your choice, automatic A/B/C lettering, shared axes |
| **Transforms** | percent of control, 0-100 normalization, log10 / ln / log2, z-score, baseline subtraction, ratio to a column, mean of replicates |
| **Projects** | `.plotea` files holding data, plots and composite figures; undo/redo, reusable styles, batch export, **backup copy every two minutes** with recovery after a crash, recent projects list |

### Beyond Prism

- **Free, no license key**: MIT-licensed code, nothing to activate.
- **A Methods paragraph ready to paste** (Methods tab of the Analyses
  panel), in French or English whatever the interface language: error
  bars and sample sizes, the test actually run, the correction, the star
  thresholds, the fit model, the software versions. It describes what
  Plotea computed, never what it did not do.
- **An analysis report in one document** (**File ▸ Analysis report**), as a
  PDF or a standalone HTML page: figure, settings, every result, warnings,
  Methods in French and in English, software versions, and the data with
  their fingerprint (SHA-256), to check later that they are the same. For
  one plot or the whole project; the data can stay out, the fingerprint
  remains. The original file is named, never its folder.
- **A standalone Python script** (**File ▸ Python script**): the code that
  redoes the figure and its tests from the data, without Plotea. To attach to
  a paper or give to a colleague; Plotea runs it before saving it and checks
  that it finds the same results.
- **Recommended test from the declared experimental design** (Welch for
  independent groups, paired t for the same subjects), never from a
  normality test, with its explanation; the test can still be changed.
- **95 % confidence band** on nonlinear fits, computed with the delta
  method.
- **Preview at true physical size**: the figure is shown in millimetres, at
  the column width of the target journal.
- **SVG/PDF with editable text** (`svg.fonttype: none`, `pdf.fonttype: 42`):
  labels stay editable in Illustrator or Inkscape.
- **Group names that never overlap**: too long for the room they have,
  they break between words, or slant at 45° when a single word does not
  fit. A rotation chosen by hand always wins.
- **Broken Y axis** (Axes section) to show small and very large values
  together: two parts that read as one plot, break marks, statistics and
  legend drawn once, composite figures included.
- **Monochrome mode** (hatching and a grey palette) for black-and-white
  printing.
- **Dark theme** for the interface; the figure itself always stays on a white
  background.
- **French or English interface**, down to Qt's standard dialogs: the closing
  prompt offers "Save / Quit without saving / Cancel" in English, and
  "Enregistrer / Quitter sans enregistrer / Annuler" in French.
- **One statistical test per figure**: the same for every pair rather than
  chosen case by case, so Student's t and Mann-Whitney never end up mixed in
  the same legend.
- **Undo / redo** on data as well as formatting, with quick successive edits
  merged into a single step.
- **Large datasets**: beyond a few thousand points, series are rasterized in
  vector output and the overlay of individual points is capped on screen.
  The statistics always use every value. A 120,000-point scatter plot renders
  in 0.2 s.
- **Error log** you can read (**Help ▸ Error log**): whatever the engine
  catches to keep the window open is kept there with its full traceback, and
  written to a file you can attach to a bug report.
- **The session is remembered**: window size, panel layout, light or dark
  theme and the last folder used come back on the next launch.
  **View ▸ Reset layout** recovers a lost panel.

---

## Installation

### Standalone application (recommended)

No Python to install: download the archive for your system from the
[releases page](https://github.com/Pierokarei/Plotea/releases/latest), unzip
it and run `Plotea`. Everything is included: the interpreter, Qt and the
scientific stack.

| System | Archive | On first launch |
|---|---|---|
| Windows 10 / 11 | `Plotea-<version>-windows.zip` | **Extract All**, then run `Plotea\Plotea.exe`. At "Windows protected your PC": **More info → Run anyway**. |
| macOS 14.4 or later (Apple M1 chips and later) | `Plotea-<version>-macos.zip` | Drag `Plotea.app` into Applications. When macOS refuses: **System Settings → Privacy & Security → Open Anyway** (right-click → **Open** on macOS 14). |
| Linux (Ubuntu 24.04 or newer) | `Plotea-<version>-linux.tar.gz` | `tar xzf` the archive, then run `./Plotea/Plotea`. |

These warnings appear because Plotea is not signed with a paid certificate;
they do not come back afterwards. Each release page details the steps.
Intel Macs install Plotea from source.

To build the application yourself:

```bash
pip install pyinstaller
python tools/build_app.py             # the dist/Plotea folder
python tools/build_app.py --archive   # plus the archive to hand out
```

The result is in `dist/`: a `Plotea` folder on Windows and Linux, a
`Plotea.app` on macOS. On Linux, a `plotea.desktop` file is written as well;
install it with
`desktop-file-install --dir=~/.local/share/applications dist/plotea.desktop`.

The [plotea.spec](plotea.spec) file drives the build. It leaves out unused Qt
modules (WebEngine, QML, Multimedia…), which roughly halves the size of the
package.

### From source

Python 3.10 or later is required.

```bash
git clone <your-repository> plotea
cd plotea
python -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate
```

```powershell
.venv\Scripts\Activate.ps1
```

Then install and run:

```bash
pip install -e .
plotea
```

Without installing, from the project folder:

```bash
pip install -r requirements.txt
python -m plotea
```

### Notes per system

- **Linux**: also install Qt's system libraries if they are missing:
  `sudo apt install libxcb-cursor0 libxkbcommon-x11-0` (Debian / Ubuntu).
  Helvetica and Arial are replaced automatically by Nimbus Sans or Liberation
  Sans; for output identical to the journals', install `fonts-liberation`.
- **macOS**: shortcuts are made with `⌘` (cmd) instead of `Ctrl`; they are
  listed below for [each system](#shortcuts). Building the application needs
  Apple's tools: if `lipo` or `git` ask for the Xcode license, accept it with
  `sudo xcodebuild -license`. Helvetica only ships as a system font collection
  (`.ttc`), which matplotlib does not read reliably: Plotea uses Arial, whose
  metrics are identical.
- **Windows**: Arial is used in place of Helvetica (identical metrics).
  **Avoid very long paths**: Qt's DLLs fail to load beyond the Windows path
  limit. Put the virtual environment in a short path, for example
  `C:\venvs\plotea`.

---

### New versions

On first launch, a banner offers to check once a day whether a new
version exists. Nothing happens without your consent, and nothing is sent
but a simple request to GitHub for the public list of versions; nothing is
downloaded or installed without you. A version that fixes calculations
which may change results says so. **Help → Check for updates** at any
time; the daily check is turned on and off in the same menu.

### Reporting a problem

**Help ▸ Report a problem** prepares a GitHub issue with what it takes to
understand: versions, system, settings of the plot on screen and latest
errors. The issue is public: your data are never in it, and the names of
files, accounts, groups and columns Plotea recognises are masked. Everything
is shown first, and can be corrected. Plotea sends nothing itself: it opens
the page in your browser, where you submit it. Without a GitHub account,
**Copy the report** lets you send it another way.

## Getting started

1. **File ▸ Example datasets** loads a dataset ready to plot, or **Import
   data** (`Ctrl+O`, or `⌘O` on a Mac) opens a CSV/Excel file with a preview.
2. In the **Formatting** panel on the right, choose the plot type, then the
   X-axis column, the Y value columns and, optionally, a grouping column.
3. Choose the journal **theme** in the toolbar.
4. Turn on **Statistics ▸ Comparisons and annotations** to get the tests and
   the significance bars.
5. **Export the figure**: the **Copy** (PNG to the clipboard) and **Export**
   buttons are in the main toolbar. SVG or PDF for a submission, PNG 600 dpi
   for a document. Shortcuts: `Ctrl+Shift+C` to copy and `Ctrl+E` to export
   (`⇧⌘C` and `⌘E` on a Mac).

### Two data layouts

**Long format** (recommended): one column holds the group, another the
value. Pick the column in "Group by":

| Treatment | Viability |
|---|---|
| Control | 100.01 |
| Control | 102.69 |
| Drug A | 82.14 |

**Wide format**: one column per group. Tick several columns under
"Y values":

| Healthy | Tumor | Metastasis |
|---|---|---|
| 7.11 | 14.99 | 4.01 |
| 11.94 | 11.09 | 12.35 |

For curves whose standard deviations are already computed, tick the matching
columns under **Error columns**, in the same order as the Y series.

**Means already computed**: the figures of a paper, or a Prism table
entered as mean / SD / N. One row per group:

| Diet | Mean | SD | n |
|---|---|---|---|
| Standard | 27.4 | 1.9 | 10 |
| High-fat | 41.8 | 4.6 | 10 |

Such a table is recognised by its column names; otherwise choose bars and
tick **Means already computed**. The error can be an SD, an SEM or a 95 %
CI. t tests, ANOVA (classical or Welch's, one-way or two-way), Tukey and
Dunnett give the same P values as with the measurements. Rank tests, paired
tests, normality and outliers need the measurements: Plotea says so instead
of computing them. Example "Published summaries (mean, SD, n)".

If the paper gives an **upper and a lower limit** (an interval, extremes),
choose that error: the error bars go exactly that far, even when uneven.
These limits do not tell the SD: the groups are drawn, not compared.

### Ambiguous numbers and codes

"1,234" is 1234 in the United States and 1.234 in France. Plotea relies on
the other values of the table ("0.5" is enough to settle it). When nothing
settles it:

- on **import**, the preview says which value was taken; the **Decimal mark**
  setting changes it before importing;
- when **pasting** and in **Convert to numbers**, Plotea shows the two
  possible values and asks which one is right;
- when **typing**, the status bar says which value was taken.

A column of codes starting with a zero ("01", "02") stays text, so that
subjects keep their names. If they are numbers, such as times "00", "05",
"10", right-click the column header, then **Convert to numbers**.

### Which analysis to choose?

You know what you did, not always which test goes with it. The **Which
analysis to choose?** button (Statistics section, or Plot menu) asks a few
questions: which factors did you study, are the same subjects found from one
level to the next, is the measurement a quantity or a score? Plotea then
suggests the analysis, says why, and sets it up: two-way ANOVA, repeated
measures, mixed model when measurements are missing, nested model for several
measurements per subject, rank tests for scores…

The answer comes from the design of the experiment, never from the look of the
data. The table serves to count and to warn: incomplete subjects, groups that
are too small, wells or sections of one animal counted as several (the animal
is then what counts). Everything can be undone with `Ctrl+Z`
(`⌘Z` on a Mac).

### How many subjects?

Before the experiment: **Plot** ▸ **How many subjects?...** calculates the
number of subjects to plan, the power given by those you have, or the smallest
difference they allow you to see. Two groups or more, paired subjects, several
measurements per subject, proportions; the subjects lost along the way are
added.

- **The power is that of the test Plotea recommends** (Welch, Games-Howell,
  Dunnett T3, Fisher...), a little more demanding on small groups than the
  Student's t of the usual calculators.
- **The standard deviation** is taken from the plot on screen when it shows
  one, with a reminder: estimated on few subjects, it is often too small.
- **The difference** is yours to give: the smallest one that would matter, not
  that of an earlier trial.
- **Copy the justification** gives the sentence an ethics committee or a
  journal expects.

### Paired tests

The **Before-after** plot shows what a bar chart of two means hides: a
line joins each subject's measurements, and you see whether all of them
moved the same way. The recommended test there is the paired t; Wilcoxon
and, beyond two conditions, the repeated-measures ANOVA, the mixed model or
Friedman are chosen explicitly.

A paired test compares two measurements of the **same** subject, so Plotea
needs to know which is which:

- **Long format**: fill in the **Pairing** column (subject, patient,
  replicate) in the Statistics section. Without it, Plotea refuses to compute
  rather than compare unrelated observations.
- **Wide format**: the table row does the pairing: row 3 of "Before" and row 3
  of "After" are the same subject.

A subject missing one of its two measurements is left out of the comparison;
the pairing of the others is not shifted.

### Coming from Prism

The page [Moving from Prism to Plotea](docs/from-prism.md) covers it all:
where each Prism analysis is, and what is still missing.

**File ▸ Import data** also opens Prism `.pzfx` files. Each data table
becomes a Plotea table, together with the plot Prism would have drawn from
it when Plotea can draw it:

| Prism table | In Plotea |
|---|---|
| XY (replicates or mean / SD / N) | curve, mean ± error |
| Column | bars, one per group |
| Grouped | grouped bars (row × column) |
| Survival | Kaplan-Meier curves with the log-rank test |
| Contingency | stacked bars, Fisher's exact test or chi-square |
| Parts of whole | pie, with the count and the share of each part |
| Multiple variables | the data only, for now |

Values excluded in Prism are left out, as Prism does, and counted in the
message at the end of the import. Prism's graphs and analyses, stored in a
format only Prism reads, are not carried over. Prism 10 `.prism` files must
first be saved as `.pzfx` from Prism.

### Transforms

**Data ▸ Transform** (`Ctrl+M`, or `⌘M` on a Mac) derives a new table and
never modifies the original: percent of control, 0 to 100 normalization,
logarithms, z-score, baseline subtraction, ratio to a reference column, or
mean of replicates with SD, SEM and n. The preview shows the result before you
confirm, and the new table is named `<source> [transform]`.

### Composite figures

**Plot ▸ New composite figure** (`Ctrl+Shift+T`, or `⇧⌘T` on a Mac) opens a
tab that assembles several plots into one figure: grid of your choice, A/B/C
letters in panel order, shareable X or Y axes. Each panel keeps its own theme,
so a Nature-style dose-response curve can sit next to a Cell-style histogram.
Export applies to the whole figure.

### Undo / redo

`Ctrl+Z` and `Ctrl+Y` (`⌘Z` and `⌘Y` on a Mac) cover data editing, formatting,
creating and deleting plots, transforms and composite figures. A burst of
quick edits counts as a single step, as in a text editor.

### Safe saving and earlier versions

A save is written beside the file, forced to the disk, read back, and only
replaces the old one once complete: a full disk, a crash or a power cut
leave the previous file whole. A file held for a moment by an antivirus or
OneDrive is waited for rather than lost.

Each save keeps the version it replaces, in Plotea's own folder rather than
beside the project: the last 20, then one a day for 30 days. **File ▸
Earlier versions** lists them and opens one without touching the file;
saving it restores it, and the state it replaces is kept in turn. A
project renamed or moved keeps its history, and a file that no longer
opens offers its last version.

A long save shows its progress and can be stopped: the previous file stays
intact. An unchanged table is not written again.

### Agreement of two methods (Bland-Altman)

Two columns, one per method, one row per subject: the **Bland-Altman**
plot shows for each subject the difference of the two measurements against
their mean, with the bias and the 95% limits of agreement (bias ± 1.96
SD), and optionally their confidence intervals and the difference as a
percentage of the mean. The "Two peak flow meters" example uses the data
of the original paper (Bland and Altman, *Lancet*, 1986).

### Heat maps

One row per item (gene, sample…) named by "Group by", one column per
condition ticked under "Y values" - or, in long format, the rows in
"Group by" and the columns in "Subgroup". The cells show the values,
the z-score by row (the usage for gene expression) or by column, or
the correlation between columns (Pearson or Spearman); rows and columns can be reordered
by hierarchical clustering to bring similar profiles together, with
the clustering trees (dendrograms) drawn along the matrix. A diverging
scale centred on 0 for centred values, a sequential one otherwise, both
readable by the colour-blind; missing cells in grey.

### Repeated measures with gaps (mixed model)

One mouse missing one day, and a repeated-measures ANOVA drops it whole. The
**Mixed model** test keeps all its measurements: give the subject column
under **Pairing**. When nothing is missing, it gives exactly the
repeated-measures ANOVA.

With two factors (a treatment and a time, say), draw bars with "Group by"
and "Subgroup": the table gives the effect of each and their interaction.
Plotea reads from the subjects' names which of the two factors is repeated
and writes it above the results; if your mice are numbered 1, 2, 3 in every
group, say so under **Same subjects across**. It assumes that measurements
are missing at random. Example "Longitudinal follow-up".

### Several measurements per subject (nested data)

Ten cells of one mouse are not worth ten mice: they resemble one another, and
counting them one by one multiplies false discoveries. Under
**Experimental design**, choose **Several measurements per subject**, then the
column naming the **Subjects** (mouse, culture, patient). Plotea then counts
the subjects:

- the bar is the mean of the subjects, and the error bars and n are theirs; on
  the plot, one large dot per subject, with its measurements small behind it;
- the recommended test is the **nested model**, which takes into account how
  many measurements each one gave; the other tests, chosen by hand, compare
  the means of the subjects, and this is how two factors are handled;
- the results tab says how much of the variance comes from the subjects: if it
  is a large share, add mice rather than cells.

If a column names subjects measured several times and the design does not say
so, Plotea warns you. Example "Cells per mouse".

### Multiple tests

For a proteome, a transcriptome or a series of assays: the **Volcano** plot
runs one test per row between two conditions (Welch's t by default,
Student's or paired t, Mann-Whitney), corrects
the p-values for the number of rows (Benjamini-Hochberg by default) and
colours those that stay significant, beyond a smallest effect if you set
one. One line per gene and one column per replicate, named `KO_1`, `KO_2`,
`WT_1`…; or, in long format, the gene in "Group by" and the condition in
"Subgroup". With the paired t, `KO_1` is compared with `WT_1`, `KO_2` with
`WT_2`; in long format, "Pairing" names the subject. Mann-Whitney needs
enough values: with three against three it cannot show anything, and Plotea
says so. The whole table is in the **Multiple tests** tab; example
"Proteome".

### Parts of a whole

What share each category takes: cell types, genotypes, causes. The **Parts of
a whole** plot shows them as a pie, a ring or a stacked bar, with the
percentage, the value or both. One row per part, its name in "Group by" and
its value in "Y values"; several columns make as many charts side by side.
Without a column of values, Plotea counts the rows.

If your values count subjects, tick **These are counts**: each share gets its
95% confidence interval, and **Compare with a distribution** sets it against
a theory (9 : 3 : 3 : 1, or equal shares) with a chi-square goodness-of-fit
test, or an exact binomial test for two parts. On percentages, neither would
mean anything: Plotea does not give them. Example "Mendel's peas".

### Outliers

The **Outliers** tab of the Analyses panel flags, group by group, the values
too far from the others. In the **Statistics** section:

- **Grubbs** (the default) looks for one value at a time: two outliers close
  to each other can hide each other;
- **ROUT** (Motulsky and Brown, 2006), the method Prism recommends, finds
  several together; **Q** is the share of false alarms accepted, 1 % by
  default.

Plotea flags and never removes anything: leaving a measurement out is a
decision to be justified in the article, and not by a test alone.

### Comparing fitted curves

With several series (a "Group by" column, or several Y columns) and a fit
model, the **Compare** list in the Curve fitting section asks the
question: "logEC50 different between series?", or "One curve for all
series?". The answer is the extra sum-of-squares F test, Prism's: does the
same curve with this parameter shared fit clearly worse? It is computed on
every replicate, and the result shows on the figure and in the Fits tab,
with each series' value and the shared one.

### Survival with several variables (Cox regression)

Two groups of patients who also differ by age or stage are not compared by
their curves alone. On a **survival** plot, tick **Cox regression** and the
covariates to take into account: Plotea gives the **hazard ratio** of each
variable, the others being equal, with its 95% confidence interval and its P
value, in the **Cox** tab. A number counts per unit, a text per category;
"Reference" chooses the group the others are compared with, and **Draw ▸
Hazard ratios** draws the forest plot seen in papers.

The model assumes that each effect stays the same from the start to the end
of the follow-up. Plotea checks it (Grambsch and Therneau's test) and says
so when a variable departs from it; "Stratify by" then gives it a baseline
hazard of its own. It also warns when there are too few events, and refuses
to give a figure that does not exist (a category without any event). Example
"Cohort adjusted for age and stage".

### Standard curve assays

ELISA, Bradford, BCA, qPCR: standards and samples in one XY table, as in
Prism: the standards' concentration in X, **the samples' X left empty**.
Choose a model (4PL, straight line…) under Curve fit and tick **Quantify
unknowns**; two optional columns give the sample names and their dilution
factor. Replicates of a sample are averaged, the concentration read off the
curve, then multiplied by the dilution, with its 95 % CI, which combines
the uncertainty of the curve and the scatter of the sample's repeated
measurements (the more replicates, the narrower it gets). That scatter is
assumed constant over the range; when it grows with the signal, as often
with an ELISA, choose the 1/Y² **Weighting**: low samples get a true and much
narrower interval. An asymmetric standard curve fits better with a 5PL. Nothing is extrapolated: a sample
beyond the standards is reported "Above the range (> 1000)" or "Below the
range (< 7.8)". Results in the **Assay** tab; example "ELISA assay
(standard curve)".

### Area under the curve

On a curve, the **Area under the curve** section computes the area by the
trapezoidal rule from Y = 0, the first value of each curve (the incremental
area of a glucose tolerance test) or a fixed value: net area, area above
and below the baseline, peak (Cmax, Tmax), Bailer's standard error and
95 % CI. With a subject column (a mouse, a patient), each gets its own
area, and **Compare areas between groups** turns them into a table and a
bar chart with its tests: groups compared on the subjects' areas, as they
should be. Example "Glucose tolerance".

### ROC curves

A diagnosis column with two values (diseased / healthy) and one column per
marker - or, as in Prism, two columns of values: the healthy, then the
diseased. The **ROC** plot draws sensitivity against 100 % − specificity;
the **ROC** tab gives the area under the curve with its 95 % CI (DeLong)
and its P value against 0.5, the optimal cut-off (Youden's index) with
sensitivity and specificity and their Wilson intervals. A marker lower in
the diseased is recognised and read the other way round ("< 39.6").
Markers measured on the same patients are compared with DeLong's test for
paired curves. Example "Diagnostic biomarkers".

### Python script

**File ▸ Python script** saves two files to be kept together: the script, and
a CSV of only the columns the figure uses. The script needs Python with numpy,
pandas, SciPy and matplotlib, not Plotea:

```bash
python "Cell viability.py"
```

It reads the CSV, redoes the tests, draws the figure (PDF and PNG) and prints
each result beside Plotea's. Every type of plot and every test is covered.
Common tests are written with SciPy; a few longer computations (mixed model,
exact Friedman, ROC curves, areas) are Plotea's own functions, copied. The
comments follow the interface language.

Plotea runs the script before saving it. Should it miss a result, you would be
told. A fingerprint of the data (SHA-256) also reveals, later on, a CSV that
was changed.

Not redone, and the script says so: the broken Y axis, and the search for a
free spot for the names on a volcano plot. The script redoes a single plot:
for a composite figure, export them one by one.

### Two-factor designs

With a **Group by** column and a **Subgroup** column, Plotea compares the
subgroups *within each category* (for example WT against Mutant at 0 h, then at
6 h, then at 24 h) and places the significance bars above the pairs concerned.
The descriptive table details each "category / subgroup" cell.

The **Two-way ANOVA** tab of the Analyses panel gives the effect of each
factor and their interaction, with type III sums of squares (the right ones
for unbalanced designs), F, p and partial eta².

### Shortcuts

| Windows and Linux | Mac | |
|---|---|---|
| `Ctrl+O` | `⌘O` | Import data |
| `Ctrl+Shift+O` | `⇧⌘O` | Open a project |
| `Ctrl+S` | `⌘S` | Save the project |
| `Ctrl+E` | `⌘E` | Export the figure |
| `Ctrl+Z` / `Ctrl+Y` | `⌘Z` / `⌘Y` | Undo / redo |
| `Ctrl+T` | `⌘T` | New plot |
| `Ctrl+Shift+T` | `⇧⌘T` | New composite figure |
| `Ctrl+D` | `⌘D` | Duplicate the plot |
| `F2` | `F2` | Rename the plot |
| `Ctrl+M` | `⌘M` | Transform data |
| `Ctrl+Shift+C` | `⇧⌘C` | Copy the figure as PNG |
| `Ctrl+C` / `Ctrl+V` | `⌘C` / `⌘V` | Copy / paste in the table |
| `Del` | `⌫` | Clear the selected cells |

On a Mac, `⌘` is the cmd key, `⇧` the shift key and `⌫` the delete key. If
`F2` changes the brightness of the screen there, press `fn` + `F2`.

---

## Using the engine without the interface

All the rendering is independent of Qt, so it can be scripted. Example data
come in the interface language; French is the default, so switch to English
first to get English column names:

```python
from matplotlib.figure import Figure
from plotea import i18n
from plotea.core import demo, export, plotting
from plotea.core.plotspec import PlotSpec
from plotea.core.themes import get_theme

i18n.set_language("en")
data = demo.viability()
spec = PlotSpec(plot_type="bar", group="Treatment", y=["Viability"],
                theme="Nature", ylabel="Viability (%)", stats_enabled=True)

figure = Figure(figsize=get_theme(spec.theme).figsize("single"))
info = plotting.render(figure, spec, data.df)

for comparison in info.comparisons:
    print(comparison.a, "vs", comparison.b, comparison.stars)

export.save_figure(figure, export.ExportOptions("figure.png", "PNG (raster)",
                                                dpi=600))
```

Export format names such as `"PNG (raster)"` are internal keys: they stay the
same whatever the language.

---

## Architecture

```
plotea/
  core/            engine, with no dependency on Qt
    cells.py       what a cell holds: imported, typed or pasted
    checked.py     settings read from a file, checked one by one
    guards.py      infinite values, unreadable formulas: said, never fatal
    dataset.py     CSV/Excel import, cleaning, reshaping
    themes.py      journal themes (rcParams + palettes)
    plotspec.py    serializable description of a figure
    plotting.py    matplotlib rendering of each plot type
    stats.py       tests, multiplicity corrections, p-value formatting
    fitting.py     fit models and confidence bands
    cox.py         Cox regression and proportional hazards
    parts.py       parts of a whole, expected distribution
    export.py      SVG / PDF / EPS / PNG / TIFF writing
    script.py      the figure and its tests as a standalone Python script
    script_parts.py functions copied into those scripts
    project.py     .plotea format, saved styles
    panel.py       composite figures and lettering
    transforms.py  normalization, logarithms, % of control...
    history.py     snapshot-based undo stack
    enums.py       machine keys and displayed labels
    diagnostics.py error log
    demo.py        synthetic datasets
  i18n.py          interface language (French is the source language)
  locales/         translations, one JSON file per language
  resources/       application icon, drawn in code
  ui/              PyQt6 interface
    main_window.py assembly, menus, actions
    projects.py    open, save, backup copy
    session.py     what is remembered from one launch to the next
    editing.py     undo / redo on the interface side
    data_view.py   editable spreadsheet
    canvas.py      true-size preview
    inspector.py   formatting panel
    panel_editor.py composite figure editor
    stats_view.py  result tables
    dialogs.py     import / export / about
    style.py       Qt stylesheet (light and dark)
    widgets.py     vector icons and reusable widgets
```

`tools/make_icons.py` regenerates `plotea.png` and `plotea.ico` from the
vector drawing in `plotea/resources`, so the taskbar and the desktop shortcut
never drift apart.

### Language and file compatibility

Options are stored as **keys** (`sem`, `holm`, `hill4_log`), never as their
French label. Changing the interface language therefore breaks no saved file:
a project created in French opens in English, and the other way round. When
reading, a key, a current label or a label from an earlier version are all
accepted: old projects migrate when opened, with no conversion step.

The `.plotea` format is a zip archive: `project.json` (metadata and plots)
plus one CSV per table. A project therefore stays readable even without
Plotea.

---

## Tests

The [Statistical validation](docs/statistical-validation.md) page gives,
for each analysis, the method used, its reference (paper, published
dataset) and the test that checks Plotea computes it correctly.

```bash
pip install -e ".[dev]"
pytest -m "not gui"         # quick run, no window: 1982 tests, ~2 min
pytest                      # 2424 tests, about 8 minutes
pytest tests/test_anova.py  # a single suite
pytest -k paired            # a single topic (paired tests)
```

The quick run leaves out the tests that open a Plotea window (marked `gui`
automatically): it is for while working, the whole suite for before each
commit, and the CI always runs the whole suite.

| Suite | Covers |
|---|---|
| `test_engine.py` | rendering of every plot type, 6 themes, fits, every export format |
| `test_import.py` | European CSV, separators, encodings, Excel workbooks |
| `test_pzfx.py` | Prism import, checked on real Prism files |
| `test_contingency.py` | Fisher, chi-square, odds ratio and relative risk, checked against published results |
| `test_flat_bars.py` | bars, boxes and violins lying flat: brackets to the right of the values, titles and limits that follow their axis |
| `test_layout.py` | group names that never overlap, the journal's font and editable text in exported files |
| `test_performance.py` | nothing is computed or written twice, and the least changed value always is; a save stopped without loss |
| `test_design.py` | guided choice of an analysis: each design leads to the expected test and really runs it; replicates of one subject, missing answers |
| `test_mixed.py` | mixed model: published R results (pbkrtest, nlme), equality with the ANOVA when nothing is missing, simulated false alarms and bias |
| `test_power.py` | number of subjects and power: published G*Power results, announced power against thousands of simulated experiments analysed by Plotea |
| `test_nested.py` | several measurements per subject: published example of Sokal and Rohlf, equality with the t test and ANOVA of the means, simulated false alarms, drawing, script and Prism import |
| `test_ranks.py` | Friedman and Spearman: exact p against full enumeration and the 1937 tables, Šidák corrections |
| `test_multiple.py` | multiple tests (t, paired t, Mann-Whitney): each row against SciPy, simulated false discoveries, volcano, 20,000 rows |
| `test_fit_weights.py` | 5PL and 1/Y² weighting: Prism's equation, weighted least squares solved by hand, assay coverage |
| `test_fit_names.py` | fitted parameters: “Bottom” is the lower plateau even when the curve falls, and it is the one compared |
| `test_fit_compare.py` | curve comparison, checked against the analysis of covariance and on its false-alarm rate |
| `test_methods.py` | Methods paragraph: the test named is the one that ran, both languages match |
| `test_paired.py` | before-after: one line per subject, paired t recommended, Wilcoxon on request |
| `test_recommended.py` | recommended test from the declared design; Welch and Brown-Forsythe ANOVA, Games-Howell and Dunnett T3 checked by their identities and by simulation under unequal variances |
| `test_bland_altman.py` | Bland-Altman: the bias and limits of the 1986 paper recovered |
| `test_heatmap.py` | heat maps: z-scores, correlation, clustering, colour scales |
| `test_silent_errors.py` | what went wrong without a word: empty count cells, counts that are not, curves the points do not determine, tables of thousands of groups, saving every type on every example |
| `test_standard_curve.py` | standard curve assays: 4PL solved by hand, the textbook inverse prediction interval, dilutions, out of range |
| `test_auc.py` | area under the curve: trapezoids, baseline crossings, Bailer's error, simulated coverage |
| `test_cox.py` | Cox regression: published output of R (`survival`, `cox.zph`), Therneau's example solved by hand, simulated coverage and false alarms, forest plot |
| `test_parts.py` | parts of a whole: Mendel's peas, chi-square and binomial against SciPy, Wilson's intervals, drawing, Prism import |
| `test_roc.py` | ROC curves: Hanley and McNeil's published area, DeLong, Youden, Wilson, simulated paired test |
| `test_columns_tables.py` | renamed columns, renamed, copied and deleted tables, examples opening as made |
| `test_table_switch.py` | each table gets its plot back, table on screen and data the same |
| `test_broken_axis.py` | broken axis: two parts, one legend, impossible breaks refused, composite figures |
| `test_stats_fixes.py` | grouped bars, paired tests, missing values |
| `test_anova.py` | two-way ANOVA, one test for every pair |
| `test_advanced_stats.py` | Dunnett, repeated-measures ANOVA, outliers (Grubbs; ROUT against its authors' example and GraphPad's published simulations) |
| `test_validation.py` | descriptives, ANOVA and Tukey, Holm and Benjamini-Hochberg corrections against their definitions and the published 1995 example |
| `test_validation_page.py` | the Statistical validation page cites only tests that exist |
| `test_survival.py` | Kaplan-Meier and log-rank, checked against a published trial |
| `test_transforms.py` | the nine transforms and their dialog |
| `test_history.py` | undo / redo |
| `test_undo.py` | each setting of the panels can be undone and redone, on its own; a click changes nothing else, and a palette colours the series |
| `test_panels.py` | composite figures, lettering, persistence |
| `test_data_table.py` | spreadsheet: typing, clipboard, context menus |
| `test_dialogs.py` | import, export and transform dialogs |
| `test_project_files.py` | opening and saving projects |
| `test_recovery.py` | backup copy, guarded discards, recent projects |
| `test_summary.py` | means already computed (mean, SD, n): same results as with the measurements, refusal of what needs them |
| `test_modified_mark.py` | a project is marked modified when it changed, and only then |
| `test_safe_saving.py` | all-or-nothing saving (process killed mid-write), earlier versions and how long they are kept |
| `test_session.py` | icon, remembered layout, last folder |
| `test_right_results.py` | same fits whatever the unit (hours or seconds, µmol/L or mol/L), survival coded 0/1, 1/2 or yes/no, no two-way ANOVA with an empty combination, p-value corrections without the comparisons that cannot be made |
| `test_no_data_lost.py` | a cell reopened without losing a digit, pasting with empty cells and extra columns, importing “NA”, “01” and “<0.01”, asking when “1,234” can be read in two ways, a table missing from a project, asking before a file is overwritten, one backup copy per window |
| `test_hostile_files.py` | damaged or trap project refused, or repaired and said so, archive that fills the memory, Prism file with a DTD, infinite or constant values, unreadable formula, bounded log |
| `test_script.py` | exported Python script: for each type of plot, test, model and correction, it runs, finds Plotea's results and draws the same figure; no setting of a project becomes code in it |
| `test_analysis_report.py` | analysis report: same numbers as the panel, attached data true to their fingerprint, nothing of what must stay out |
| `test_report.py` | reporting a problem: nothing that names the study or the person, nothing lost when the link is too long |
| `test_updates.py` | new versions: consent asked first, once a day, never the network in tests |
| `test_docs.py` | Prism → Plotea page: every label quoted exists, links land, stated gaps still true; README shortcuts also given for the Mac, and truly Plotea's |
| `test_speed.py` | speed: stylesheet set once, before the widgets; quick run without windows |
| `workflows/test_workflows.py` | whole sessions through the interface (import, columns, colours, renaming, undo, saving, reopening, in English) checked against oracles computed straight from the file |
| `workflows/test_invariance.py` | row order, an unused column, style, saving: none changes a result, for every example |
| `workflows/test_project_roundtrip.py` | a project comes back from its file exactly: "NA" groups, "001" codes, numbers to the bit, tables of one file name |
| `test_startup.py` | application startup, arguments, self-test |
| `test_window_actions.py` | window actions: plots, tabs, export, styles |
| `test_debt.py` | keys vs labels, error log, large volumes |
| `test_feedback.py` | feedback from real use: switching plot types, access to export, language |
| `test_i18n.py` | French untouched, English complete, language choice |
| `test_release.py` | single version number, release archives, release notes |
| `test_gui.py` | the full interface, end to end |

The tests run offscreen (`QT_QPA_PLATFORM=offscreen`) and without a
matplotlib display, so they pass in continuous integration. The
[.github/workflows/tests.yml](.github/workflows/tests.yml) workflow runs them
on Linux, macOS and Windows, with Python 3.11 and 3.13, and can also build the
standalone binaries for all three systems on demand.

`test_stats_fixes.py` and `test_anova.py` compare the p-values and sums of
squares produced by the application with calculations done by hand, and check
that pairing holds up against missing values and row order. Visual outputs
are written to `tests/_out/`.

---

## License

MIT, see [LICENSE](LICENSE). Plotea is affiliated neither with GraphPad nor
with the journals whose styles it imitates.
