# Moving from Prism to Plotea

*[Version française](prism-vers-plotea.md)*

This page is for people who know GraphPad Prism and want to do the same in
Plotea: bring their files over, find each analysis, and know what is still
missing. It describes Plotea 1.4.0.

Plotea is free and open source. It does not copy Prism screen by screen:
most analyses are there, but arranged differently.

## 1. Bringing Prism files over

**“File” ▸ “Import data...”** opens `.pzfx` files. Each data table becomes
a Plotea table, with the plot Prism would have drawn from it:

| Prism table | In Plotea |
|---|---|
| XY (replicates, or mean / SD / N) | curve, mean ± error |
| Column (values, mean / SD / N, or upper and lower limits) | bars, one per group |
| Grouped (values, mean / SD / N, or upper and lower limits) | grouped bars (row × column) |
| Survival | Kaplan-Meier curves, with the log-rank |
| Contingency | stacked bars, Fisher's exact test or chi-square |
| Nested | bars, with one dot per subcolumn (the subject) and its measurements |
| Parts of whole | pie, with the count and the share of each part |
| Multiple variables | the data only, for now |

- **Values excluded** in Prism (blue italics) are left out, as Prism does,
  and counted in the message at the end of the import.
- Prism's **graphs and analyses** are stored in a format only Prism reads:
  they are not brought over. The data are.
- **`.prism`** files (Prism 10) must first be saved as `.pzfx` from Prism.
- A table can also be copied in Prism and pasted into Plotea: **“Edit” ▸
  “Paste data”** (Ctrl+V, or ⌘V on a Mac).

## 2. The main difference: plain tables, chosen columns

In Prism, a table type is chosen at the start, and the analyses hang from
it. In Plotea, a table is a plain spreadsheet. For each plot, its **type**
and the **columns** it uses are then chosen in the **“Formatting”** panel:

- **“Plot type”**: bars, box plot, survival, ROC…
- **“Data”**: **“Y values”** (what is measured), **“Group by”** (the column
  of groups), **“Subgroup”** (a second factor), **“X axis”** for curves.

Two layouts are accepted: the **long format** (one row per measurement, a
column saying the group - the most flexible) and the **wide format** (one
column per group, as in a Prism Column table). The
[README](../README.en.md#two-data-layouts) describes both.

A plot remembers its settings for each table: you can move from one table
to another and back without losing anything.

## 3. Where each Prism analysis is

Results show in the **“Analyses”** panel at the bottom, in tabs; **“Copy”**
and **“Export CSV”** take out the table on screen.

| In Prism | In Plotea |
|---|---|
| Column statistics | **“Descriptive”** tab |
| t test (unpaired, Welch), Mann-Whitney | **“Statistics”** section, **“Test”**: “Student's t”, “Welch's t”, “Mann-Whitney” |
| Paired t test, Wilcoxon | “Paired t”, “Paired Wilcoxon”, with the **“Pairing”** column (long format) or in wide format |
| One-way ANOVA + Tukey | “ANOVA + Tukey” |
| Welch ANOVA + Games-Howell or Dunnett T3 | “Welch ANOVA”, then **“Pairs after Welch”** |
| Brown-Forsythe ANOVA | “Brown-Forsythe ANOVA”; Prism shows both at once, Plotea the one you choose |
| t test or ANOVA from mean, SD (or SEM) and N | bars, **“Means already computed”**; same tests, same P values as with the measurements |
| Kruskal-Wallis + Dunn | “Kruskal-Wallis + Dunn” |
| Comparison with a control (Dunnett) | “Dunnett (vs control)”, then **“Control”** |
| Repeated-measures ANOVA | “Repeated-measures ANOVA” (Greenhouse-Geisser correction) |
| Mixed-effects model (repeated measures, missing values) | “Mixed model (missing measurements)”, with the **“Pairing”** column; with two factors, on bars with a **“Subgroup”**, the **“Same subjects across”** list says which factor is repeated; REML and Kenward-Roger, as Prism 11 |
| Nested t test, nested ANOVA | **“Experimental design”**: “Several measurements per subject”, then the **“Subjects”** column; REML and Kenward-Roger, variance between subjects kept at zero or above, as Prism does by default |
| Power and sample size (StatMate) | **“Plot”** ▸ **“How many subjects?...”** |
| Friedman + Dunn | “Friedman + Dunn”, with the **“Pairing”** column or in wide format; exact P value for small samples |
| Two-way ANOVA | bars with **“Group by”** and **“Subgroup”**; **“Two-way ANOVA”** tab |
| Multiple comparisons correction | **“Correction”**: Bonferroni, Šidák, Holm, Holm-Šidák, Benjamini-Hochberg (FDR) |
| Multiple tests (one per row: t, paired t, Mann-Whitney), volcano plot | “Multiple tests (volcano)” type; **“Multiple tests”** tab |
| Outliers (Grubbs, ROUT) | **“Statistics”** section, **“Outliers”**; results in the **“Outliers”** tab |
| Contingency table (Fisher, chi-square) | “Contingency (counts)” type; odds ratio, relative risk and Cramér's V in the **“Effects”** tab |
| Cox regression | “Survival (Kaplan-Meier)” type, **“Cox regression”** and the covariates; hazard ratios in the **“Cox”** tab |
| Survival (Kaplan-Meier, log-rank) | “Survival (Kaplan-Meier)” type; median survival under **“Descriptive”** |
| Nonlinear regression | **“Curve fitting”** section, **“Model”**; parameters, R² and errors in the **“Fits”** tab |
| Asymmetric dose-response (5PL) | **“Model”**: “Asymmetric 5PL dose-response (linear X)” or “Asymmetric 5PL dose-response (X = log concentration)” |
| Weight a fit (1/Y, 1/Y²) | **“Weighting”**, **“Curve fitting”** section |
| Compare fits (F test) | **“Compare”**: “One curve for all series?” or a parameter (EC50…) |
| Interpolate a standard curve | **“Quantify unknowns (rows without X)”**; **“Assay”** tab |
| Area under curve | **“Area under the curve”** section; **“Areas”** tab |
| ROC curve | “ROC curve (diagnosis)” type; **“ROC”** tab |
| Bland-Altman | “Bland-Altman (agreement)” type; **“Effects”** tab |
| Correlation (Pearson, Spearman) | scatter plot, **“Correlation”** in the **“Curve fitting”** section; **“Correlation”** tab; or a heat map of the correlations between columns |
| Normalize, remove a baseline, transform | **“Data” ▸ “Transform data...”** |
| Before-after graph | “Paired before-after” type |
| Heat map | “Heat map” type |

The **“Recommended test”** choice follows from the
**“Experimental design”** you declare, never from a normality test: Welch's t for two
independent groups, a Welch ANOVA followed by Games-Howell beyond that,
paired t for two conditions on the same subjects. Until the design is
specified, or when it has several factors or several times, no test is
run: Plotea asks for it. The **“Which analysis to choose?”** button then asks
a few questions and sets up the suitable analysis, with one or two factors,
repeated or not. The “Comparisons” tab explains the choice;
nonparametric tests are chosen explicitly.

What Prism does not have: the **“Methods”** tab writes the paragraph to
paste into the paper, in English or French, from what was actually
computed; and
**“File” ▸ “Analysis report...”** gathers the figure, the results, the settings
and the data in one PDF or HTML page. **“File” ▸ “Python script...”** writes
the code that redoes the figure and its tests, without Plotea or Prism.

## 4. Formatting and exporting

- **“Style” ▸ “Journal theme”**: Nature, Science, Cell, PNAS… font, column
  width and palette follow each journal's guidelines.
- **“File” ▸ “Export figure...”**: SVG, PDF and EPS with text editable in
  Illustrator or Inkscape; PNG, TIFF and JPEG up to 1200 dpi.
- **“Plot” ▸ “New composite figure”**: several plots on one figure,
  lettered A, B, C.
- **“Broken Y axis”** (**“Axes”** section) for small and very large values
  on one plot.
- **“Style” ▸ “Save current style...”** to reuse a look.

## 5. What Plotea does not do yet

So that you do not find out halfway through an analysis:

- **Multiple variables** tables are imported but not plotted yet;
- **XY** tables entered with upper and lower limits or a CV are plotted
  without these error bars;
- **mixed model**: one or two factors, not three; **nested model**: a single
  one (with two factors, the means per subject are compared);
- **ROUT**: on groups, not yet on the points of a fitted curve;
- **Cox regression**: no interactions, nor covariates changing with time;
- **weighting** by 1/Y and 1/Y² only, neither 1/X nor 1/X²;
- **power**: neither survival, nor correlations, nor groups of unequal
  sizes.

Missing something else, or is one of these essential to you?
[Say so](https://github.com/Pierokarei/Plotea/issues/new/choose): that is
what decides what comes next.

## 6. Getting started

**“File” ▸ “Example datasets”** opens a ready example for each plot type:
cell viability, dose-response, survival, contingency, ELISA assay, glucose
tolerance, biomarkers (ROC)… Starting from the example closest to your data
is often the quickest way.
