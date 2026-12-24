"""The Methods paragraph of a figure, written from what was computed.

Everything said here is read from the figure's settings and from what the
render actually did - the test that ran, not the one that was asked for;
the groups that were compared, not the ones in the table - so the paragraph
cannot promise an analysis Plotea did not perform.

French or English, whatever the interface speaks: a French researcher often
writes in English. The two languages are kept side by side, phrase for
phrase, and a test checks that neither lacks a sentence the other has.
"""
from __future__ import annotations

import platform

from . import fitting
from . import stats as st

LANGUAGES = ("fr", "en")

PHRASES = {
    "en": {
        "mean_error": "Data are shown as mean ± {error}",
        "mean_only": "Data are shown as means",
        "box": ("Box plots show the median and interquartile range, "
                "whiskers extending to 1.5 times the interquartile range"),
        "violin": ("Violin plots show the distribution of each group "
                   "(kernel density estimate)"),
        "points": "; individual values are overlaid",
        "points_nested": ("; large dots are the means of each subject, small "
                          "dots its individual measurements"),
        "nested_unit": ("{observations} measurements were made on {subjects} "
                        "subjects ({subject}); n is the number of subjects"),
        "nested_means": (", and means and error bars are those of the means "
                         "of each subject"),
        "nested_shape": ", while the shapes show every measurement",
        "nested": ("Groups were compared with a linear mixed-effects model, "
                   "fitted by restricted maximum likelihood (REML), with "
                   "{factor} as a fixed effect and the subject, nested within "
                   "its group, as a random effect, which accounts for the "
                   "several measurements made on each subject. Standard "
                   "errors and denominator degrees of freedom follow the "
                   "Kenward-Roger method. {pairs} compared with "),
        "nested_all": "Pairs of groups were",
        "nested_control": "Each group and {control} were",
        "nested_other": ("In these tests each subject counts once, by the "
                         "mean of its measurements."),
        "from_summary": ("Means and {given} were taken as reported, not "
                         "computed from individual values; any comparison "
                         "was made from them and the sample sizes."),
        "given_sd": "standard deviations", "given_sem": "SEMs",
        "given_ci95": "95% confidence intervals",
        "given_limits": "upper and lower limits",
        "limits": "the limits entered",
        "n_each": " (n = {n} per group).",
        "n_range": " (n = {low}-{high} per group).",
        "sem": "SEM", "sd": "SD", "ci95": "95% confidence interval",
        "minmax": "range (minimum to maximum)",
        "auto": ("The test was chosen a priori from the experimental "
                 "design (independent groups), without assuming equal "
                 "variances; "),
        "auto_lead": "groups were compared with ",
        "chosen_lead": "Groups were compared with ",
        "omnibus_then": "{omnibus} followed by {followed}",
        "pairs_all": "all pairs of groups were compared",
        "pairs_control": "each group was compared with {control}",
        "paired_by": ", subjects being matched by {column}",
        "correction": ("P values were adjusted for multiple comparisons with "
                       "the {method} method."),
        "holm": "Holm", "bonferroni": "Bonferroni", "sidak": "Šidák",
        "holm_sidak": "Holm-Šidák",
        "fdr_bh": "Benjamini-Hochberg (false discovery rate)",
        "friedman_exact": ("The P value of the Friedman test is exact, "
                           "counted over every ordering within the {n} "
                           "subjects measured in all conditions."),
        "friedman_approx": ("The Friedman test used the {n} subjects "
                            "measured in all conditions (chi-square "
                            "approximation)."),
        "correlation": ("The association between {x} and {y} was measured "
                        "with {coefficient}{interval}{p}."),
        "pearson": "Pearson's correlation coefficient",
        "spearman": "Spearman's rank correlation coefficient",
        "corr_ci_pearson": (", with its 95% confidence interval from "
                            "Fisher's transformation"),
        "corr_ci_spearman": (", with its 95% confidence interval from "
                             "Fisher's transformation (variance of Bonett "
                             "and Wright)"),
        "corr_exact": "; its P value is exact (all permutations)",
        "parts": "{what} are shown as percentages of their total",
        "parts_n": " (n = {n})",
        "parts_ci": (", with 95% confidence intervals from Wilson's score "
                     "method"),
        "parts_chi2": ("The observed distribution was compared with {theory} "
                       "by a chi-square goodness-of-fit test (chi-square = "
                       "{stat}, {df} degrees of freedom, P = {p})."),
        "parts_binomial": ("The observed distribution was compared with "
                           "{theory} by an exact two-tailed binomial test "
                           "(P = {p})."),
        "parts_equal": "equal shares",
        "parts_expected": "the expected one ({shares})",
        "volcano": ("Each of the {rows} rows was compared between {a} and "
                    "{b} with {test}{n}. {corrected}"),
        "volcano_adjusted": ("P values were adjusted for the number of tests "
                             "with the {method} method, and rows were "
                             "retained at an adjusted P < 0.05{least}."),
        "volcano_raw": ("P values were not adjusted for the number of tests, "
                        "and rows were retained at P < 0.05{least}."),
        "volcano_least_difference": (" and an absolute difference between "
                                     "means of at least {least}"),
        "volcano_least_log2": (" and an absolute log2 ratio of at least "
                               "{least}"),
        "volcano_axes": ("The volcano plot shows {effect} against the -log10 "
                         "of the unadjusted P value."),
        "volcano_difference": "the difference between means",
        "volcano_log2": "the log2 ratio of the means",
        "volcano_n": " (n = {n} per condition)",
        "volcano_n_range": " (n = {low}-{high} per condition)",
        "two_way": ("A two-way ANOVA with type III sums of squares tested the "
                    "effects of {a} and {b} and their interaction; within "
                    "each level of {a}, levels of {b} were compared with "),
        "rm": ("A repeated-measures ANOVA tested the effect of {factor} "
               "(subjects: {subject}); the Greenhouse-Geisser-corrected P "
               "value is reported alongside. Pairs of conditions were "
               "compared with "),
        "mixed": ("A linear mixed-effects model, fitted by restricted maximum "
                  "likelihood (REML), tested {effects}, with {random}. It "
                  "used every available measurement ({observations} from "
                  "{subjects} subjects, {incomplete} of whom had missing "
                  "values), assuming that they are missing at random. "
                  "Standard errors and denominator degrees of freedom follow "
                  "the Kenward-Roger method{corrected}. {pairs} were compared "
                  "with "),
        "mixed_one": "the effect of {factor}",
        "mixed_two": "the effects of {a}, {b} and their interaction",
        "mixed_subject": "the subject ({subject}) as a random effect",
        "mixed_subject_both": ("the subject ({subject}) and its interactions "
                               "with both factors as random effects"),
        "mixed_corrected": ("; P values corrected for non-sphericity "
                            "(Greenhouse-Geisser) are reported alongside"),
        "mixed_pairs": "Pairs of conditions",
        "mixed_cells": "The levels of {b} within each {a}",
        "threshold": "Differences were considered significant at P < 0.05",
        "stars": (" (* P < 0.05, ** P < 0.01, *** P < 0.001, "
                  "**** P < 0.0001)"),
        "grubbs": ("Grubbs' test (alpha = 0.05) flagged {count} value(s) "
                   "as possible outliers; all values were kept in the "
                   "analyses."),
        "rout": ("The ROUT method (Q = {q}%) flagged {count} value(s) as "
                 "possible outliers; all values were kept in the analyses."),
        "km": "Survival was estimated with the Kaplan-Meier method",
        "km_ci": (", with 95% confidence bands from Greenwood's variance on "
                  "the log(-log) scale"),
        "km_censor": "; censored observations are marked by ticks.",
        "km_n": " (n = {n}; {events} events).",
        "logrank": "Survival curves were compared with the log-rank test.",
        "logrank_pairs": ("Pairs of groups were compared with log-rank tests "
                          "and the P values adjusted with the {method} "
                          "method."),
        "cox": ("Hazard ratios were estimated by Cox proportional hazards "
                "regression on {variables} ({n} subjects, {events} events; "
                "Efron's method for ties), with Wald 95% confidence "
                "intervals{strata}."),
        "cox_strata": ", stratified by {name}",
        "cox_ph": ("The proportional hazards assumption was examined with "
                   "the Grambsch-Therneau test (global P = {p})."),
        "ct_display_percent": ("Bars show the percentage of each outcome "
                               "within each group"),
        "ct_display_counts": "Bars show the number of subjects per outcome",
        "ct_test": "{test} tested the association between group and outcome.",
        "fisher": "Two-sided Fisher's exact test",
        "chi2": "Pearson's chi-square test",
        "chi2_yates": "The chi-square test with Yates' continuity correction",
        "ct_effects": ("The odds ratio and the relative risk are given with "
                       "95% confidence intervals (Woolf and Katz methods)."),
        "ct_pairs": ("Pairs of groups were compared with the same test and "
                     "the P values adjusted with the {method} method."),
        "fit": ("Curves were fitted by least-squares regression to {model}, "
                "each replicate being treated as an individual point"),
        "weight_y": (", with weights of 1/Y (Y of the fitted curve, by "
                     "iterative reweighting)"),
        "weight_y2": (", with weights of 1/Y² (Y of the fitted curve, by "
                      "iterative reweighting)"),
        "scatter_none": "assumed constant",
        "scatter_y": "assumed proportional to the signal",
        "scatter_y2": ("its standard deviation being assumed proportional to "
                       "the signal"),
        "fit_ci": ("; shaded areas show the 95% confidence band of the fit "
                   "(delta method)"),
        "fit_end": ".",
        "assay": ("Unknown samples were quantified on the standard curve: "
                  "their concentration was read off the fitted curve from "
                  "the mean signal of their replicates{dilution}, with a "
                  "95% interval combining the uncertainty of the curve and "
                  "the scatter of the replicate measurements (residual "
                  "variance of the fit, {scatter}); samples outside "
                  "the range of the standards were reported as such, "
                  "without extrapolation."),
        "assay_dilution": ", then multiplied by the dilution factor",
        "roc": ("The ability of {markers} to distinguish “{positive}” "
                "({n_pos}) from “{negative}” ({n_neg}) subjects was assessed "
                "with ROC curves; areas under the curves are given with 95% "
                "confidence intervals by DeLong's method and tested against "
                "0.5."),
        "roc_lower": ("For {markers}, lower in “{positive}” subjects, "
                      "values were read in reverse."),
        "roc_cut": ("Optimal cut-offs maximise Youden's index; sensitivity "
                    "and specificity are given with Wilson score intervals."),
        "roc_compare": ("Areas under the curves of markers measured on the "
                        "same subjects were compared with DeLong's test for "
                        "correlated ROC curves{correction}."),
        "roc_correction": ", P values being adjusted by the {method} method",
        "auc": ("Areas under the curves were computed by the trapezoidal "
                "rule from {base}{per}."),
        "auc_zero": "Y = 0",
        "auc_first": ("the first value of each curve (incremental area)"),
        "auc_value": "Y = {value}",
        "auc_subject": ", one area per {subject}",
        "auc_se": ("; their standard errors were derived from the SEM at "
                   "each X (Bailer's method), with 95% confidence intervals "
                   "from Student's t with Satterthwaite's degrees of "
                   "freedom"),
        "compare_one": ("Whether a single curve fits all series was tested "
                        "with the extra sum-of-squares F test."),
        "compare_param": ("Whether {param} differs between {series} was "
                          "tested with the extra sum-of-squares F test."),
        "software": ("Figures and analyses were produced with Plotea {plotea}"
                     " (Python {python}, NumPy {numpy}, SciPy {scipy}, "
                     "matplotlib {mpl})."),
        "and": "and",
        "series_all": "the {count} series",
        "paired_lines": ("Each line joins the values of one subject "
                         "(n = {n} subjects)"),
        "paired_mean": "; the marks beside show the mean ± {error}",
        "auto_paired": ("The test was chosen a priori from the "
                        "experimental design (the same subjects in both "
                        "conditions); "),
        "paired_rows": ", each row of the table being one subject",
        "rows": "the rows of the table",
        "ba": ("Agreement between {a} and {b} was assessed with the "
               "Bland-Altman method: for each subject (n = {n}), the "
               "difference between the two measurements ({diff}) is "
               "plotted against their mean. The bias is the mean "
               "difference, and the 95% limits of agreement are the bias "
               "± 1.96 SD of the differences{ci}."),
        "ba_abs": "{a} - {b}",
        "ba_pct": "{a} - {b}, as a percentage of their mean",
        "ba_ci": ("; their 95% confidence intervals follow Bland and "
                  "Altman (1999)"),
        "ba_p": ("Whether the bias differs from zero was tested with a "
                 "one-sample t test on the differences."),
        "heat_values": ("The heat map shows the values of {rows} rows by "
                        "{cols} columns."),
        "heat_z_rows": ("The heat map shows {rows} rows by {cols} columns, "
                        "each row standardised to a mean of 0 and an SD of 1 "
                        "(z-scores)."),
        "heat_z_columns": ("The heat map shows {rows} rows by {cols} "
                           "columns, each column standardised to a mean of 0 "
                           "and an SD of 1 (z-scores)."),
        "heat_correlation": ("The heat map shows Pearson's correlation "
                             "coefficients between the {cols} columns."),
        "heat_spearman": ("The heat map shows Spearman's rank correlation "
                          "coefficients between the {cols} columns."),
        "heat_cluster": ("{what} were ordered by hierarchical clustering "
                         "(average linkage, Euclidean distance, optimal leaf "
                         "ordering)."),
        "heat_rows": "Rows", "heat_columns": "Columns",
        "heat_both": "Rows and columns",
        "semicolon": "; ",
    },
    "fr": {
        "mean_error": "Les données sont présentées en moyenne ± {error}",
        "mean_only": "Les données sont présentées en moyennes",
        "box": ("Les boîtes à moustaches montrent la médiane et l'écart "
                "interquartile, les moustaches s'étendant jusqu'à 1,5 fois "
                "l'écart interquartile"),
        "violin": ("Les violons montrent la distribution de chaque groupe "
                   "(estimation par noyau)"),
        "points": " ; les valeurs individuelles sont superposées",
        "points_nested": (" ; les gros points sont les moyennes de chaque "
                          "sujet, les petits ses mesures"),
        "nested_unit": ("{observations} mesures ont été faites sur {subjects} "
                        "sujets ({subject}) ; n est le nombre de sujets"),
        "nested_means": (", et les moyennes et barres d'erreur sont celles "
                         "des moyennes de chaque sujet"),
        "nested_shape": ", tandis que les formes montrent toutes les mesures",
        "nested": ("Les groupes ont été comparés par un modèle linéaire à "
                   "effets mixtes, ajusté par maximum de vraisemblance "
                   "restreint (REML), avec {factor} comme effet fixe et le "
                   "sujet, imbriqué dans son groupe, comme effet aléatoire, "
                   "ce qui tient compte du fait que chaque sujet a été "
                   "mesuré plusieurs fois. Les erreurs types et les degrés de liberté "
                   "du dénominateur suivent la méthode de Kenward et Roger. "
                   "{pairs} par "),
        "nested_all": "Les paires de groupes ont été comparées",
        "nested_control": "Chaque groupe a été comparé à {control}",
        "nested_other": ("Dans ces tests, chaque sujet compte une seule fois, "
                         "par la moyenne de ses mesures."),
        "from_summary": ("Les moyennes et les {given} ont été repris tels "
                         "que rapportés, sans calcul à partir des valeurs "
                         "individuelles ; toute comparaison a été faite à "
                         "partir d'eux et des effectifs."),
        "given_sd": "écarts-types", "given_sem": "SEM",
        "given_ci95": "intervalles de confiance à 95 %",
        "given_limits": "limites haute et basse",
        "limits": "limites saisies",
        "n_each": " (n = {n} par groupe).",
        "n_range": " (n = {low} à {high} par groupe).",
        "sem": "SEM", "sd": "SD", "ci95": "intervalle de confiance à 95 %",
        "minmax": "étendue (minimum à maximum)",
        "auto": ("Le test a été choisi a priori d'après le plan "
                 "expérimental (groupes indépendants), sans supposer "
                 "l'égalité des variances ; "),
        "auto_lead": "les groupes ont été comparés par ",
        "chosen_lead": "Les groupes ont été comparés par ",
        "omnibus_then": "{omnibus} {followed} ",
        "pairs_all": "toutes les paires de groupes ont été comparées",
        "pairs_control": "chaque groupe a été comparé à {control}",
        "paired_by": ", les sujets étant appariés par {column}",
        "correction": ("Les valeurs de p ont été ajustées pour les "
                       "comparaisons multiples par la méthode de {method}."),
        "holm": "Holm", "bonferroni": "Bonferroni", "sidak": "Šidák",
        "holm_sidak": "Holm-Šidák",
        "fdr_bh": "Benjamini-Hochberg (taux de fausses découvertes)",
        "friedman_exact": ("La valeur de p du test de Friedman est exacte, "
                           "dénombrée sur tous les ordres possibles au sein "
                           "des {n} sujets mesurés dans toutes les "
                           "conditions."),
        "friedman_approx": ("Le test de Friedman a porté sur les {n} sujets "
                            "mesurés dans toutes les conditions "
                            "(approximation du khi²)."),
        "correlation": ("L'association entre {x} et {y} a été mesurée par "
                        "{coefficient}{interval}{p}."),
        "pearson": "le coefficient de corrélation de Pearson",
        "spearman": "le coefficient de corrélation des rangs de Spearman",
        "corr_ci_pearson": (", avec son intervalle de confiance à 95 % par "
                            "la transformation de Fisher"),
        "corr_ci_spearman": (", avec son intervalle de confiance à 95 % par "
                             "la transformation de Fisher (variance de "
                             "Bonett et Wright)"),
        "corr_exact": (" ; sa valeur de p est exacte (toutes les "
                       "permutations)"),
        "parts": "{what} : parts en pourcentage du total",
        "parts_n": " (n = {n})",
        "parts_ci": (", avec leurs intervalles de confiance à 95 % (méthode "
                     "de Wilson)"),
        "parts_chi2": ("La répartition observée a été comparée à {theory} par "
                       "un test du khi² d'ajustement (khi² = {stat}, {df} "
                       "degrés de liberté, p = {p})."),
        "parts_binomial": ("La répartition observée a été comparée à "
                           "{theory} par un test binomial exact bilatéral "
                           "(p = {p})."),
        "parts_equal": "des parts égales",
        "parts_expected": "la répartition attendue ({shares})",
        "volcano": ("Chacune des {rows} lignes a été comparée entre {a} et "
                    "{b} par {test}{n}. {corrected}"),
        "volcano_adjusted": ("Les valeurs de p ont été ajustées pour le "
                             "nombre de tests par la méthode de {method}, et "
                             "les lignes ont été retenues pour un p ajusté "
                             "< 0,05{least}."),
        "volcano_raw": ("Les valeurs de p n'ont pas été ajustées pour le "
                        "nombre de tests, et les lignes ont été retenues "
                        "pour p < 0,05{least}."),
        "volcano_least_difference": (" et une différence des moyennes d'au "
                                     "moins {least} en valeur absolue"),
        "volcano_least_log2": (" et un log2 du rapport d'au moins {least} en "
                               "valeur absolue"),
        "volcano_axes": ("Le graphique en volcan montre {effect} en fonction "
                         "du -log10 de la valeur de p non ajustée."),
        "volcano_difference": "la différence des moyennes",
        "volcano_log2": "le log2 du rapport des moyennes",
        "volcano_n": " (n = {n} par condition)",
        "volcano_n_range": " (n = {low} à {high} par condition)",
        "two_way": ("Une ANOVA à deux facteurs avec sommes des carrés de type "
                    "III a testé les effets de {a} et de {b} et leur "
                    "interaction ; à chaque niveau de {a}, les niveaux de {b} "
                    "ont été comparés par "),
        "rm": ("Une ANOVA à mesures répétées a testé l'effet de {factor} "
               "(sujets : {subject}) ; la valeur de p corrigée de "
               "Greenhouse-Geisser est rapportée en regard. Les paires de "
               "conditions ont été comparées par "),
        "mixed": ("Un modèle linéaire à effets mixtes, ajusté par maximum de "
                  "vraisemblance restreint (REML), a testé {effects}, avec "
                  "{random}. Il utilise toutes les mesures disponibles "
                  "({observations} mesures de {subjects} sujets, dont "
                  "{incomplete} avec des mesures manquantes), en supposant "
                  "qu'elles manquent au hasard. Les erreurs types et les "
                  "degrés de liberté du dénominateur suivent la méthode de "
                  "Kenward et Roger{corrected}. {pairs} ont été comparés par "),
        "mixed_one": "l'effet de {factor}",
        "mixed_two": "les effets de {a}, de {b} et de leur interaction",
        "mixed_subject": "le sujet ({subject}) comme effet aléatoire",
        "mixed_subject_both": ("le sujet ({subject}) et ses interactions avec "
                               "les deux facteurs comme effets aléatoires"),
        "mixed_corrected": (" ; les valeurs de p corrigées de l'absence de "
                            "sphéricité (Greenhouse-Geisser) sont rapportées "
                            "en regard"),
        "mixed_pairs": "Les couples de conditions",
        "mixed_cells": "Les niveaux de {b} au sein de chaque {a}",
        "threshold": ("Les différences ont été considérées comme "
                      "significatives pour p < 0,05"),
        "stars": (" (* p < 0,05 ; ** p < 0,01 ; *** p < 0,001 ; "
                  "**** p < 0,0001)"),
        "grubbs": ("Le test de Grubbs (alpha = 0,05) a signalé {count} "
                   "valeur(s) potentiellement aberrante(s) ; toutes les "
                   "valeurs ont été conservées dans les analyses."),
        "rout": ("La méthode ROUT (Q = {q} %) a signalé {count} valeur(s) "
                 "potentiellement aberrante(s) ; toutes les valeurs ont été "
                 "conservées dans les analyses."),
        "km": "La survie a été estimée par la méthode de Kaplan-Meier",
        "km_ci": (", avec des bandes de confiance à 95 % issues de la "
                  "variance de Greenwood sur l'échelle log(-log)"),
        "km_censor": " ; les observations censurées sont marquées d'un trait.",
        "km_n": " (n = {n} ; {events} événements).",
        "logrank": "Les courbes de survie ont été comparées par le test du "
                   "log-rank.",
        "logrank_pairs": ("Les paires de groupes ont été comparées par des "
                          "tests du log-rank, les valeurs de p étant "
                          "ajustées par la méthode de {method}."),
        "cox": ("Les rapports de risques ont été estimés par une régression "
                "de Cox à risques proportionnels sur {variables} ({n} "
                "sujets, {events} événements ; ex æquo traités par la "
                "méthode d'Efron), avec leurs intervalles de confiance à "
                "95 % de Wald{strata}."),
        "cox_strata": ", en stratifiant par {name}",
        "cox_ph": ("L'hypothèse des risques proportionnels a été examinée par "
                   "le test de Grambsch et Therneau (p global = {p})."),
        "ct_display_percent": ("Les barres montrent le pourcentage de chaque "
                               "issue au sein de chaque groupe"),
        "ct_display_counts": ("Les barres montrent le nombre de sujets par "
                              "issue"),
        "ct_test": "{test} a testé l'association entre groupe et issue.",
        "fisher": "Le test exact de Fisher bilatéral",
        "chi2": "Le test du khi² de Pearson",
        "chi2_yates": "Le test du khi² avec correction de continuité de Yates",
        "ct_effects": ("L'odds ratio et le risque relatif sont donnés avec "
                       "leurs intervalles de confiance à 95 % (méthodes de "
                       "Woolf et de Katz)."),
        "ct_pairs": ("Les paires de groupes ont été comparées par le même "
                     "test, les valeurs de p étant ajustées par la méthode "
                     "de {method}."),
        "fit": ("Les courbes ont été ajustées par régression aux moindres "
                "carrés selon {model}, chaque réplicat étant traité comme "
                "un point individuel"),
        "weight_y": (", avec une pondération en 1/Y (Y de la courbe ajustée, "
                     "par repondérations successives)"),
        "weight_y2": (", avec une pondération en 1/Y² (Y de la courbe "
                      "ajustée, par repondérations successives)"),
        "scatter_none": "supposée constante",
        "scatter_y": "supposée proportionnelle au signal",
        "scatter_y2": ("dont l'écart-type est supposé proportionnel au "
                       "signal"),
        "fit_ci": (" ; les zones ombrées montrent la bande de confiance à "
                   "95 % de l'ajustement (méthode delta)"),
        "fit_end": ".",
        "assay": ("Les échantillons inconnus ont été dosés sur la gamme "
                  "étalon : leur concentration a été lue sur la courbe "
                  "ajustée à partir du signal moyen de leurs "
                  "réplicats{dilution}, avec un intervalle à 95 % qui "
                  "combine l'incertitude de la courbe et la dispersion des "
                  "mesures répétées (variance résiduelle de l'ajustement, "
                  "{scatter}) ; les échantillons hors de la gamme "
                  "des étalons ont été signalés comme tels, sans "
                  "extrapolation."),
        "assay_dilution": ", puis multipliée par le facteur de dilution",
        "roc": ("La capacité de {markers} à distinguer les sujets "
                "« {positive} » ({n_pos}) des sujets « {negative} » "
                "({n_neg}) a été "
                "évaluée par des courbes ROC ; les aires sous les courbes "
                "sont données avec leur intervalle de confiance à 95 % par "
                "la méthode de DeLong et comparées à 0,5."),
        "roc_lower": ("Pour {markers}, plus faibles chez les sujets "
                      "« {positive} », les valeurs ont été lues en sens "
                      "inverse."),
        "roc_cut": ("Les seuils optimaux maximisent l'indice de Youden ; "
                    "sensibilité et spécificité sont données avec leur "
                    "intervalle de Wilson."),
        "roc_compare": ("Les aires sous les courbes des marqueurs mesurés "
                        "sur les mêmes sujets ont été comparées par le test "
                        "de DeLong pour courbes ROC appariées{correction}."),
        "roc_correction": (", les valeurs de p étant ajustées par la méthode "
                           "de {method}"),
        "auc": ("Les aires sous les courbes ont été calculées par la "
                "méthode des trapèzes à partir de {base}{per}."),
        "auc_zero": "Y = 0",
        "auc_first": ("la première valeur de chaque courbe (aire "
                      "incrémentale)"),
        "auc_value": "Y = {value}",
        "auc_subject": ", une aire par {subject}",
        "auc_se": (" ; leurs erreurs types ont été tirées de la SEM à "
                   "chaque X (méthode de Bailer), avec des intervalles de "
                   "confiance à 95 % selon la loi de Student aux degrés de "
                   "liberté de Satterthwaite"),
        "compare_one": ("L'adéquation d'une courbe unique pour toutes les "
                        "séries a été testée par le test F des sommes de "
                        "carrés supplémentaires."),
        "compare_param": ("La différence de {param} entre {series} a été "
                          "testée par le test F des sommes de carrés "
                          "supplémentaires."),
        "software": ("Les figures et analyses ont été réalisées avec Plotea "
                     "{plotea} (Python {python}, NumPy {numpy}, SciPy "
                     "{scipy}, matplotlib {mpl})."),
        "and": "et",
        "series_all": "les {count} séries",
        "paired_lines": ("Chaque ligne relie les valeurs d'un même sujet "
                         "(n = {n} sujets)"),
        "paired_mean": " ; les marques à côté montrent la moyenne ± {error}",
        "auto_paired": ("Le test a été choisi a priori d'après le plan "
                        "expérimental (mêmes sujets dans les deux "
                        "conditions) ; "),
        "paired_rows": ", chaque ligne du tableau étant un sujet",
        "rows": "les lignes du tableau",
        "ba": ("La concordance entre {a} et {b} a été évaluée par la "
               "méthode de Bland-Altman : pour chaque sujet (n = {n}), la "
               "différence entre les deux mesures ({diff}) est portée en "
               "fonction de leur moyenne. Le biais est la moyenne des "
               "différences, et les limites d'agrément à 95 % sont le biais "
               "± 1,96 écart-type des différences{ci}."),
        "ba_abs": "{a} - {b}",
        "ba_pct": "{a} - {b}, en pourcentage de leur moyenne",
        "ba_ci": (" ; leurs intervalles de confiance à 95 % suivent Bland et "
                  "Altman (1999)"),
        "ba_p": ("L'écart du biais à zéro a été testé par un test t à un "
                 "échantillon sur les différences."),
        "heat_values": ("La carte de chaleur montre les valeurs de {rows} "
                        "lignes sur {cols} colonnes."),
        "heat_z_rows": ("La carte de chaleur montre {rows} lignes sur {cols} "
                        "colonnes, chaque ligne étant centrée et réduite "
                        "(scores z)."),
        "heat_z_columns": ("La carte de chaleur montre {rows} lignes sur "
                           "{cols} colonnes, chaque colonne étant centrée et "
                           "réduite (scores z)."),
        "heat_correlation": ("La carte de chaleur montre les coefficients de "
                             "corrélation de Pearson entre les {cols} "
                             "colonnes."),
        "heat_spearman": ("La carte de chaleur montre les coefficients de "
                          "corrélation des rangs de Spearman entre les "
                          "{cols} colonnes."),
        "heat_cluster": ("{what} ont été ordonnées par classification "
                         "hiérarchique (lien moyen, distance euclidienne, "
                         "ordre optimal des feuilles)."),
        "heat_rows": "Les lignes", "heat_columns": "Les colonnes",
        "heat_both": "Les lignes et les colonnes",
        "semicolon": " ; ",
    },
}

#: How each pairwise test reads in a sentence.
TESTS = {
    "en": {
        "t de Student": "two-tailed unpaired Student's t tests",
        "t de Welch": "two-tailed Welch's t tests",
        "Mann-Whitney": "two-tailed Mann-Whitney U tests",
        "t apparié": "two-tailed paired t tests",
        "Wilcoxon apparié": "Wilcoxon signed-rank tests",
        "Tukey HSD": "Tukey's HSD test",
        "Dunnett": "Dunnett's test",
        "Dunn": "Dunn's test",
        "Games-Howell": "the Games-Howell test",
        "Dunnett T3": "Dunnett's T3 test",
        "ANOVA à un facteur": "One-way ANOVA",
        "ANOVA de Welch": "A one-way Welch ANOVA",
        "ANOVA de Brown-Forsythe": "A one-way Brown-Forsythe ANOVA",
        "Kruskal-Wallis": "The Kruskal-Wallis test",
        "Friedman": "The Friedman test",
        "Modèle mixte": "contrasts estimated from the model",
        "Modèle imbriqué": "contrasts estimated from the model",
    },
    "fr": {
        "t de Student": "des tests t de Student bilatéraux non appariés",
        "t de Welch": "des tests t de Welch bilatéraux",
        "Mann-Whitney": "des tests U de Mann-Whitney bilatéraux",
        "t apparié": "des tests t appariés bilatéraux",
        "Wilcoxon apparié": "des tests des rangs signés de Wilcoxon",
        "Tukey HSD": "le test HSD de Tukey",
        "Dunnett": "le test de Dunnett",
        "Dunn": "le test de Dunn",
        "Games-Howell": "le test de Games-Howell",
        "Dunnett T3": "le test T3 de Dunnett",
        "ANOVA à un facteur": "Une ANOVA à un facteur",
        "ANOVA de Welch": "Une ANOVA de Welch à un facteur",
        "ANOVA de Brown-Forsythe": ("Une ANOVA de Brown-Forsythe à un "
                                    "facteur"),
        "Kruskal-Wallis": "Le test de Kruskal-Wallis",
        "Friedman": "Le test de Friedman",
        "Modèle mixte": "les contrastes estimés par le modèle",
        "Modèle imbriqué": "les contrastes estimés par le modèle",
    },
}

#: Each fit model as it is named in a Methods section.
MODELS = {
    "en": {
        "linear": "a straight line (linear regression)",
        "poly2": "a second-order polynomial",
        "poly3": "a third-order polynomial",
        "exp_growth": "an exponential growth model",
        "exp_decay": "a one-phase exponential decay",
        "log": "a logarithmic model",
        "power": "a power law",
        "michaelis": "the Michaelis-Menten equation",
        "hill4": ("a four-parameter logistic model (concentration on a "
                  "linear scale)"),
        "hill4_log": ("a four-parameter logistic model with X as the "
                      "log10 of concentration"),
        "hill5": ("a five-parameter (asymmetric) logistic model "
                  "(concentration on a linear scale)"),
        "hill5_log": ("a five-parameter (asymmetric) logistic model with X "
                      "as the log10 of concentration"),
        "gaussian": "a Gaussian",
        "sigmoid": "a three-parameter logistic sigmoid",
    },
    "fr": {
        "linear": "une droite (régression linéaire)",
        "poly2": "un polynôme du second degré",
        "poly3": "un polynôme du troisième degré",
        "exp_growth": "un modèle de croissance exponentielle",
        "exp_decay": "une décroissance exponentielle à une phase",
        "log": "un modèle logarithmique",
        "power": "une loi de puissance",
        "michaelis": "l'équation de Michaelis-Menten",
        "hill4": ("un modèle logistique à quatre paramètres (concentration "
                  "en échelle linéaire)"),
        "hill4_log": ("un modèle logistique à quatre paramètres, X étant le "
                      "log10 de la concentration"),
        "hill5": ("un modèle logistique asymétrique à cinq paramètres "
                  "(concentration en échelle linéaire)"),
        "hill5_log": ("un modèle logistique asymétrique à cinq paramètres, X "
                      "étant le log10 de la concentration"),
        "gaussian": "une gaussienne",
        "sigmoid": "une sigmoïde logistique à trois paramètres",
    },
}

#: Tests that correct their own family-wise error rate.
SELF_CORRECTING = {"Tukey HSD", "Dunnett", "Games-Howell", "Dunnett T3"}

#: Corrections that change a p-value: every one but "none".
CORRECTED = [key for key in st.CORRECTIONS if key != "none"]

#: Global tests whose French name is feminine: "une ANOVA ... suivie de".
FEMININE = {"ANOVA à un facteur", "ANOVA de Welch", "ANOVA de Brown-Forsythe"}


def _number(value: float, language: str) -> str:
    text = f"{value:g}"
    return text.replace(".", ",") if language == "fr" else text


def _de(text: str) -> str:
    """French "de" before what follows: "de" + "des tests" is "de tests",
    "de" + "le test" is "du test"."""
    if text.startswith("des "):
        return "de " + text[4:]
    if text.startswith("le "):
        return "du " + text[3:]
    return "de " + text


def _versions() -> dict:
    import matplotlib
    import numpy
    import scipy

    from .. import __version__
    return {"plotea": __version__, "python": platform.python_version(),
            "numpy": numpy.__version__, "scipy": scipy.__version__,
            "mpl": matplotlib.__version__}


def _sizes(rows, key="n") -> list[int]:
    return [int(r[key]) for r in rows if isinstance(r.get(key), (int, float))
            and r[key] == r[key]]              # NaN: a size not known


def _n_clause(say, sizes) -> str:
    if not sizes:
        return "."
    low, high = min(sizes), max(sizes)
    return (say["n_each"].format(n=low) if low == high
            else say["n_range"].format(low=low, high=high))


def _join(items: list[str], word: str) -> str:
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _categorical(spec, info, say, tests, language) -> list[str]:
    out = []
    sizes = _sizes(info.descriptives)
    paired_plot = spec.plot_type == "paired"
    if paired_plot:
        lead = say["paired_lines"].format(n=info.subjects)
        if spec.error_type in ("sem", "sd", "ci95", "minmax"):
            lead += say["paired_mean"].format(error=say[spec.error_type])
    elif spec.plot_type == "box":
        lead = say["box"]
    elif spec.plot_type == "violin":
        lead = say["violin"]
    elif spec.error_type in ("sem", "sd", "ci95", "minmax"):
        lead = say["mean_error"].format(
            error=say[info.error_shown or spec.error_type])
    else:
        lead = say["mean_only"]
    if paired_plot:
        out.append(lead + ".")
    else:
        if spec.show_points and not spec.uses_summary:
            lead += say["points_nested" if info.nested else "points"]
        out.append(lead + _n_clause(say, sizes))
        if info.nested:
            out.append(say["nested_unit"].format(
                observations=sum(v.size for subjects in info.nested.values()
                                 for v in subjects.values()),
                subjects=sum(map(len, info.nested.values())),
                subject=spec.stats_pair_by)
                       + say["nested_means" if spec.plot_type == "bar"
                             else "nested_shape"] + ".")
        if spec.uses_summary:
            out.append(say["from_summary"].format(
                given=say["given_" + spec.summary_kind]))

    comparisons = list(info.comparisons)
    if not spec.stats_enabled or not (comparisons or info.anova):
        return out
    pairwise = comparisons[0].test if comparisons else ""
    pairwise_text = tests.get(pairwise, pairwise)

    if info.mixed:
        crossed = info.mixed["repeated"] != "one"
        names = {"a": spec.group, "b": spec.subgroup}
        out.append(say["mixed"].format(
            effects=say["mixed_two"].format(**names) if crossed else
            say["mixed_one"].format(factor=spec.group or "condition"),
            random=say["mixed_subject_both" if info.mixed["repeated"] == "both"
                       else "mixed_subject"].format(
                           subject=spec.stats_pair_by or say["rows"]),
            corrected=say["mixed_corrected"] if info.mixed["epsilon"] else "",
            pairs=say["mixed_cells"].format(**names) if crossed
            else say["mixed_pairs"],
            **{key: info.mixed[key] for key in ("observations", "subjects",
                                                "incomplete")})
                   + tests["Modèle mixte"] + ".")
    elif info.nesting:
        against = spec.stats_mode == "vs_control" and spec.stats_control
        out.append(say["nested"].format(
            factor=spec.group or "condition",
            pairs=say["nested_control" if against else "nested_all"].format(
                control=spec.stats_control))
                   + tests["Modèle imbriqué"] + ".")
    elif info.anova and info.anova_title == "ANOVA à mesures répétées":
        out.append(say["rm"].format(factor=spec.group or "condition",
                                    subject=spec.stats_pair_by or say["rows"])
                   + pairwise_text + ".")
    elif info.anova and spec.subgroup:
        out.append(say["two_way"].format(a=spec.group, b=spec.subgroup)
                   + pairwise_text + ".")
    else:
        if spec.stats_test != "auto":
            lead = say["chosen_lead"]
        elif paired_plot or spec.design == "paired":
            lead = say["auto_paired"] + say["auto_lead"]
        else:
            lead = say["auto"] + say["auto_lead"]
        if info.omnibus and info.omnibus[0]:
            name = info.omnibus[0]
            omnibus = tests.get(name, name)
            followed = (("suivie" if name in FEMININE else "suivi")
                        if language == "fr" else "")
            then = say["omnibus_then"].format(omnibus=omnibus,
                                              followed=followed)
            follow = _de(pairwise_text) if language == "fr" else pairwise_text
            # after "compared with" / "comparés par", in the sentence's middle
            body = then[:1].lower() + then[1:] + follow
        else:
            body = pairwise_text
        if spec.stats_mode == "vs_control" and spec.stats_control:
            scope = say["pairs_control"].format(control=spec.stats_control)
        else:
            scope = say["pairs_all"]
        # French sets a space before a semicolon
        text = f"{lead}{body}{say['semicolon']}{scope}"
        if pairwise in ("t apparié", "Wilcoxon apparié") or info.friedman:
            # long format pairs by a subject column, wide format by row
            text += (say["paired_by"].format(column=spec.stats_pair_by)
                     if spec.stats_pair_by and spec.group
                     else say["paired_rows"])
        out.append(_sentence(text) + ".")
        if info.friedman:
            how = "exact" if info.friedman["exact"] else "approx"
            out.append(say[f"friedman_{how}"].format(n=info.friedman["n"]))

    if info.nested and not info.nesting:
        out.append(say["nested_other"])
    if len(comparisons) > 1 and pairwise not in SELF_CORRECTING \
            and spec.stats_correction in CORRECTED:
        out.append(say["correction"].format(
            method=say[spec.stats_correction]))
    out.append(say["threshold"]
               + (say["stars"] if spec.stats_format in ("stars", "both")
                  else "") + ".")
    if info.outliers:
        out.append(say[spec.outlier_method].format(
            count=len(info.outliers),
            q=_number(spec.outlier_q, language)))
    return out


def _survival(spec, info, say, language) -> list[str]:
    text = say["km"] + (say["km_ci"] if spec.survival_ci else "")
    sizes = _sizes(info.descriptives)
    events = _sizes(info.descriptives, "Événements")
    if sizes:
        text += say["km_n"].format(n=sum(sizes), events=sum(events))[:-1]
    out = [] if spec.is_forest else [
        text + (say["km_censor"] if spec.show_censors else ".")]
    if info.cox:
        fitted = info.cox.fit
        whole = fitted.drift(list(range(fitted.beta.size)))[1]
        out += [say["cox"].format(
            variables=_join([t.name for t in info.cox.terms], say["and"]),
            n=fitted.n, events=fitted.events,
            strata=say["cox_strata"].format(name=info.cox.strata)
            if info.cox.strata else ""),
            say["cox_ph"].format(p=_number(float(f"{whole:.3g}"), language))]
    if spec.stats_enabled and info.omnibus:
        out.append(say["logrank"])
        if len(info.comparisons) > 1 and spec.stats_correction in CORRECTED:
            out.append(say["logrank_pairs"].format(
                method=say[spec.stats_correction]))
    return out


def _contingency(spec, info, say) -> list[str]:
    display = (say["ct_display_percent"] if spec.contingency_view == "percent"
               else say["ct_display_counts"])
    out = [display + _n_clause(say, _sizes(info.descriptives))]
    if spec.stats_enabled and info.omnibus:
        name = info.omnibus[0]
        key = {label: key for key, label in st.CONTINGENCY_LABELS.items()
               }.get(name)
        if key:
            out.append(say["ct_test"].format(test=say[key]))
        if len(info.comparisons) > 1 and spec.stats_correction in CORRECTED:
            out.append(say["ct_pairs"].format(
                method=say[spec.stats_correction]))
    if any(r.get("Mesure") == "Odds ratio" for r in info.contingency):
        out.append(say["ct_effects"])
    return out


def _xy(spec, info, say, language) -> list[str]:
    out = []
    if spec.plot_type == "line" and spec.error_type in ("sem", "sd", "ci95",
                                                        "minmax"):
        out.append(say["mean_error"].format(error=say[spec.error_type]) + ".")
    model = fitting.FIT_MODEL.normalise(spec.fit_model)
    if model != "none" and info.fits:
        text = say["fit"].format(model=MODELS[language].get(model, model))
        if spec.fit_weight != "none":
            text += say[f"weight_{spec.fit_weight}"]
        if spec.fit_ci:
            text += say["fit_ci"]
        out.append(text + say["fit_end"])
        if spec.interpolate and getattr(info, "interpolations", None):
            out.append(say["assay"].format(
                dilution=say["assay_dilution"] if spec.interp_factor
                else "", scatter=say[f"scatter_{spec.fit_weight}"]))
        comparison = info.fit_comparison
        if comparison is not None and comparison.ok:
            if comparison.shared == fitting.ONE_CURVE:
                out.append(say["compare_one"])
            else:
                labels = list(comparison.free)
                series = (_join(labels, say["and"]) if len(labels) <= 3
                          else say["series_all"].format(count=len(labels)))
                out.append(say["compare_param"].format(
                    param=comparison.shared, series=series))
    if info.correlations:
        kind = spec.correlation
        known = any(row["IC 95 % bas"] == row["IC 95 % bas"]
                    for row in info.correlations)
        exact = all(row["Calcul de p"] == "exact"
                    for row in info.correlations)
        out.append(say["correlation"].format(
            x=spec.x, y=_join(spec.y, say["and"]), coefficient=say[kind],
            interval=say[f"corr_ci_{kind}"] if known else "",
            p=say["corr_exact"] if exact else ""))
    if spec.auc and getattr(info, "aucs", None):
        base = spec.auc_baseline if spec.auc_baseline in (
            "zero", "first", "value") else "zero"
        out.append(say["auc"].format(
            base=say[f"auc_{base}"].format(
                value=f"{spec.auc_baseline_value or 0:g}"),
            per=(say["auc_subject"].format(subject=spec.auc_subject)
                 if spec.auc_subject else say["auc_se"])))
    return out


def _agreement(spec, info, say) -> list[str]:
    result = info.bland_altman or {}
    if result.get("n", 0) < 3 or len(info.groups) != 2:
        return []
    a, b = info.groups
    diff = say["ba_pct" if spec.ba_view == "percent" else "ba_abs"].format(
        a=a, b=b)
    return [say["ba"].format(a=a, b=b, n=result["n"], diff=diff,
                             ci=say["ba_ci"] if spec.ba_ci else ""),
            say["ba_p"]]


def _heatmap(spec, info, say) -> list[str]:
    shape = info.heatmap or {}
    if not shape:
        return []
    mode = shape.get("values", "values")
    out = [say[f"heat_{mode}"].format(rows=shape["rows"], cols=shape["cols"])]
    cluster = shape.get("cluster", "none")
    if cluster != "none":
        # a correlation matrix is reordered on both axes at once
        which = "both" if mode in ("correlation", "spearman") else cluster
        out.append(say["heat_cluster"].format(what=say[f"heat_{which}"]))
    return out


def _roc(spec, info, say) -> list[str]:
    rows = list(getattr(info, "rocs", []) or [])
    classes = list(getattr(info, "roc_classes", []) or [])
    if not rows or len(classes) != 2:
        return []
    negative, positive = classes
    out = [say["roc"].format(
        markers=_join([r["Marqueur"] for r in rows], say["and"]),
        positive=positive, negative=negative, n_pos=rows[0]["n positifs"],
        n_neg=rows[0]["n négatifs"])]
    lower = [r["Marqueur"] for r in rows
             if str(r["Seuil optimal"]).startswith("<")]
    if lower:
        out.append(say["roc_lower"].format(
            markers=_join(lower, say["and"]), positive=positive))
    if spec.roc_youden:
        out.append(say["roc_cut"])
    if info.comparisons:
        method = spec.stats_correction
        correction = (say["roc_correction"].format(method=say[method])
                      if len(info.comparisons) > 1
                      and method in CORRECTED else "")
        out.append(say["roc_compare"].format(correction=correction))
    return out


def _parts(spec, info, say, language) -> list[str]:
    rows = info.parts
    if not rows:
        return []
    counted = "Effectif" in rows[0]
    total = sum(r["Effectif"] for r in rows) if counted else 0
    lead = say["parts"].format(what=_join(
        list(spec.y) or [spec.group], say["and"]))
    if counted and len(info.groups) == 1:
        lead += say["parts_n"].format(n=total)
    out = [lead + (say["parts_ci"] if counted else "") + "."]
    if info.omnibus:
        _name, stat, p = info.omnibus
        theory = say["parts_expected"].format(shares=" : ".join(
            _number(round(100 * r["Attendu"] / total, 2), language) + " %"
            for r in rows)) if spec.parts_expected else say["parts_equal"]
        out.append(say["parts_binomial" if len(rows) == 2 else
                       "parts_chi2"].format(
            theory=theory, df=len(rows) - 1, p=_number(
                float(f"{p:.3g}"), language),
            stat=_number(float(f"{stat:.4g}"), language)))
    return out


def _volcano(spec, info, say, tests) -> list[str]:
    found = info.volcano
    if not found or not found["tested"]:
        return []
    a, b = found["conditions"]
    sizes = found["sizes"]
    n = (say["volcano_n"].format(n=sizes[0]) if len(sizes) == 1
         else say["volcano_n_range"].format(low=sizes[0], high=sizes[-1]))
    least = (say[f"volcano_least_{found['effect']}"].format(
        least=f"{found['min']:g}") if found["min"] else "")
    corrected = (say["volcano_raw"].format(least=least)
                 if spec.volcano_correction == "none" else
                 say["volcano_adjusted"].format(
                     method=say[spec.volcano_correction], least=least))
    name = st.TEST_LABELS[spec.volcano_test]
    return [say["volcano"].format(rows=found["tested"], a=a, b=b,
                                  test=tests[name], n=n,
                                  corrected=corrected),
            say["volcano_axes"].format(
                effect=say[f"volcano_{found['effect']}"])]


def methods_text(spec, info, language: str = "en") -> str:
    """The paragraph for one figure, in "en" or "fr"."""
    language = language if language in LANGUAGES else "en"
    say = PHRASES[language]
    tests = TESTS[language]
    if spec.plot_type in ("bar", "box", "violin", "paired"):
        sentences = _categorical(spec, info, say, tests, language)
    elif spec.plot_type == "survival":
        sentences = _survival(spec, info, say, language)
    elif spec.plot_type == "contingency":
        sentences = _contingency(spec, info, say)
    elif spec.plot_type == "bland_altman":
        sentences = _agreement(spec, info, say)
    elif spec.plot_type == "heatmap":
        sentences = _heatmap(spec, info, say)
    elif spec.plot_type in ("line", "scatter"):
        sentences = _xy(spec, info, say, language)
    elif spec.plot_type == "roc":
        sentences = _roc(spec, info, say)
    elif spec.plot_type == "parts":
        sentences = _parts(spec, info, say, language)
    elif spec.plot_type == "volcano":
        sentences = _volcano(spec, info, say, tests)
    else:
        sentences = []
    sentences.append(say["software"].format(**_versions()))
    return " ".join(s.strip() for s in sentences if s.strip())
