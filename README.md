# Plotea

**Français** · [English](README.en.md)

[![Tests](https://github.com/Pierokarei/Plotea/actions/workflows/tests.yml/badge.svg)](https://github.com/Pierokarei/Plotea/actions/workflows/tests.yml)

Figures scientifiques de qualité publication, libres et gratuites - une
alternative ouverte à GraphPad Prism. Interface PyQt6, moteur matplotlib,
statistiques SciPy.

La suite de tests est exécutée à chaque commit sous **Linux, macOS et
Windows**, en Python 3.11 et 3.13. Chaque version publiée fournit une
application autonome pour les trois systèmes, construite et testée
automatiquement ; celles de Windows et du Mac ont été lancées sur une vraie
machine, pas encore celle de Linux.

![Plotea](docs/screenshot.png)

![Figure composite](docs/screenshot_panel.png)

### Langue / Language

L'interface existe en **français** et en **anglais**. Au premier lancement,
Plotea suit la langue du système (français sur un système français, anglais
sinon) ; le choix se change ensuite dans **Affichage → Langue / Language**.

> **In English.** This README is also available in English:
> [README.en.md](README.en.md). The interface itself can be switched to
> English under **View → Langue / Language**.

Les traductions sont de simples fichiers JSON dans `plotea/locales`, indexés
par le texte français : ajouter une langue ne demande aucune ligne de Python.
`python tools/i18n_keys.py` liste ce qui manque, et la suite de tests refuse
tout texte d'interface sans traduction.

---

## Ce que fait Plotea

| | |
|---|---|
| **Import** | CSV, TSV, TXT (séparateur et décimale détectés), Excel `.xlsx` / `.xlsm` / `.xls` multi-feuilles, collage depuis Excel, **fichiers GraphPad Prism `.pzfx`** |
| **Types de graphiques** | courbes, nuages de points, histogrammes, boxplots, violin plots, barres avec erreurs (simples et groupées à deux facteurs), **courbes de survie Kaplan-Meier**, **tableaux de contingence** (barres empilées en pourcentages ou en effectifs), **avant/après apparié** (une ligne par sujet), **Bland-Altman** (concordance de deux méthodes de mesure), **cartes de chaleur** (valeurs, scores z, matrice de corrélation, classification hiérarchique), **courbes ROC** (aire sous la courbe de DeLong, seuil optimal, comparaison de marqueurs), **volcan** (un test par ligne : gènes, protéines), **parties d'un tout** (camembert, anneau ou barre empilée, comparaison à une répartition attendue) |
| **Thématiques** | Nature, Science, Cell, PNAS, Minimal, Grayscale - typographie, largeur de colonne et palette conformes aux instructions aux auteurs |
| **Export** | SVG, PDF, EPS (vectoriels, texte éditable) · PNG, TIFF, JPEG jusqu'à 1200 dpi (600 dpi par défaut) |
| **Statistiques** | t de Student / Welch / apparié, Mann-Whitney, Wilcoxon, **ANOVA de Welch ou de Brown-Forsythe + Games-Howell ou Dunnett T3**, ANOVA + Tukey, Kruskal-Wallis, **Dunnett vs contrôle**, **ANOVA à mesures répétées** (avec correction de Greenhouse-Geisser), **modèle mixte** quand des mesures manquent (REML, Kenward-Roger, un ou deux facteurs), **modèle imbriqué** pour plusieurs cellules ou puits par sujet, **Friedman + Dunn** (p exact pour les petits effectifs), **tests multiples** (un par ligne : t de Welch, de Student, apparié, Mann-Whitney), **log-rank** et **régression de Cox** (rapports de risques, risques proportionnels vérifiés) sur les courbes de survie, **test exact de Fisher et khi²** (avec ou sans correction de Yates) sur les tableaux de contingence, avec odds ratio, risque relatif et V de Cramér ; corrections Bonferroni / Šidák / Holm / Holm-Šidák / FDR ; **corrélation de Pearson ou de Spearman** avec IC 95 % ; **détection de valeurs aberrantes (Grubbs ou ROUT)** ; barres de significativité automatiques, y compris sur les barres groupées à deux facteurs |
| **Ajustements** | linéaire, polynomial, exponentiel, logarithmique, puissance, Michaelis-Menten, Hill 4PL et **5PL asymétrique** (dose-réponse), gaussienne, sigmoïde - ajustés sur chaque réplicat comme Prism, avec R², erreurs types et bande de confiance 95 % ; **pondération 1/Y ou 1/Y²** ; **comparaison de courbes** par le test F de Prism (« l'EC50 de A diffère-t-elle de celle de B ? », ou une seule courbe pour toutes les séries) ; **dosage sur gamme étalon** (ELISA, Bradford, qPCR) : concentration des échantillons inconnus avec IC 95 %, réplicats moyennés, facteur de dilution, sans extrapolation hors des étalons ; **aire sous la courbe** (méthode des trapèzes, ligne de base Y = 0, première valeur ou valeur fixée, erreur type de Bailer) avec une aire par sujet et comparaison des groupes en un clic |
| **Figures composites** | plusieurs graphiques sur une même figure, grille au choix, lettres A/B/C automatiques, axes partageables |
| **Transformations** | % du contrôle, normalisation 0-100, log10 / ln / log2, score z, soustraction de la ligne de base, rapport à une colonne, moyenne des réplicats |
| **Projets** | fichiers `.plotea` contenant données + graphiques + figures composites, annuler/rétablir, styles réutilisables, export en lot, **copie de secours toutes les deux minutes** et récupération après incident, liste des projets récents |

### Au-delà de Prism

- **Gratuit et sans licence**, code MIT, aucune activation.
- **Paragraphe « Méthodes » prêt à coller** (onglet Méthodes du panneau
  Analyses), en français ou en anglais quelle que soit la langue de
  l'interface : barres d'erreur et effectifs, test réellement exécuté,
  correction, seuil des étoiles, modèle d'ajustement, versions des
  logiciels. Il décrit ce que Plotea a calculé, jamais ce qu'il n'a pas
  fait.
- **Rapport d'analyse en un document** (**Fichier ▸ Rapport d'analyse**), en
  PDF ou en page HTML autonome : figure, réglages, tous les résultats,
  avertissements, Méthodes en français et en anglais, versions des logiciels,
  et les données avec leur empreinte (SHA-256), pour vérifier plus tard qu'il
  s'agit bien des mêmes. Pour un graphique ou tout le projet ; les données
  peuvent rester en dehors, l'empreinte y reste. Le nom du fichier d'origine y
  figure, jamais son dossier.
- **Script Python autonome** (**Fichier ▸ Script Python**) : le code qui
  refait la figure et ses tests à partir des données, sans Plotea. À joindre
  à un article ou à donner à un collègue ; Plotea l'exécute avant de
  l'enregistrer et vérifie qu'il retrouve les mêmes résultats.
- **Test recommandé d'après le plan expérimental déclaré** (Welch pour des
  groupes indépendants, t apparié pour les mêmes sujets), jamais d'après un
  test de normalité, avec son explication ; le test reste modifiable.
- **Bande de confiance 95 %** sur les ajustements non linéaires, calculée par
  la méthode delta.
- **Aperçu à la taille physique réelle** : la figure est affichée en
  millimètres, à la largeur de colonne du journal visé.
- **SVG/PDF à texte éditable** (`svg.fonttype: none`, `pdf.fonttype: 42`) :
  les étiquettes restent modifiables dans Illustrator ou Inkscape.
- **Noms de groupes qui ne se chevauchent jamais** : trop longs pour la
  place disponible, ils passent à la ligne entre les mots, ou s'inclinent à
  45° quand un seul mot ne tient pas. Une inclinaison choisie à la main
  reste prioritaire.
- **Axe Y interrompu** (section Axes) pour montrer ensemble de petites et de
  très grandes valeurs : deux parties qui se lisent comme un seul graphique,
  marques de coupure, statistiques et légende dessinées une seule fois,
  y compris dans les figures composites.
- **Mode monochrome** (hachures + palette de gris) pour l'impression N&B.
- **Thème sombre** pour l'interface, la figure restant toujours sur fond blanc.
- **Interface en français ou en anglais**, jusqu'aux dialogues standards de
  Qt : en français, le message de fermeture propose « Enregistrer / Quitter
  sans enregistrer / Annuler », pas « Save / Discard / Cancel ».
- **Un seul test statistique par figure** : le même pour toutes les paires,
  plutôt que choisi au cas par cas, ce qui évite de mélanger Student et
  Mann-Whitney dans la même légende.
- **Annuler / rétablir** sur les données comme sur la mise en forme, avec
  regroupement des retouches rapides en une seule étape.
- **Gros jeux de données** : au-delà de quelques milliers de points les
  séries sont rastérisées dans les sorties vectorielles et le nuage de points
  individuels est plafonné à l'affichage - les statistiques, elles, utilisent
  toujours toutes les valeurs. Un nuage de 120 000 points se rend en 0,2 s.
- **Journal des erreurs** consultable (**Aide ▸ Journal des erreurs**) : ce que
  le moteur rattrape pour ne pas fermer la fenêtre y est conservé avec sa trace
  complète, et écrit dans un fichier réutilisable pour un rapport de bug.
- **La session se souvient** : taille de la fenêtre, disposition des panneaux,
  thème clair ou sombre et dernier dossier utilisé sont retrouvés au
  lancement suivant. **Affichage ▸ Réinitialiser la disposition** rattrape un
  panneau égaré.

---

## Installation

### Application autonome (recommandé)

Aucun Python à installer : téléchargez l'archive de votre système sur la
page des [versions publiées](https://github.com/Pierokarei/Plotea/releases/latest),
décompressez-la, lancez `Plotea`. Tout est inclus : l'interpréteur, Qt et la
pile scientifique.

| Système | Archive | Au premier lancement |
|---|---|---|
| Windows 10 / 11 | `Plotea-<version>-windows.zip` | **Extraire tout**, puis lancer `Plotea\Plotea.exe`. Au message « Windows a protégé votre ordinateur » : **Informations complémentaires → Exécuter quand même**. |
| macOS 14.4 ou plus récent (puces Apple M1 et suivantes) | `Plotea-<version>-macos.zip` | Glisser `Plotea.app` dans Applications. Au refus de macOS : **Réglages Système → Confidentialité et sécurité → Ouvrir quand même** (clic droit → **Ouvrir** sur macOS 14). |
| Linux (Ubuntu 24.04 ou plus récent) | `Plotea-<version>-linux.tar.gz` | `tar xzf` l'archive, puis lancer `./Plotea/Plotea`. |

Ces avertissements viennent de ce que Plotea n'est pas signé par un
certificat payant ; ils ne reviennent pas ensuite. La page de chaque version
détaille la marche à suivre. Les Mac à processeur Intel installent Plotea
depuis les sources.

Pour construire l'application vous-même :

```bash
pip install pyinstaller
python tools/build_app.py             # le dossier dist/Plotea
python tools/build_app.py --archive   # plus l'archive à distribuer
```

Le résultat est dans `dist/` : un dossier `Plotea` sur Windows et Linux, un
`Plotea.app` sur macOS. Sous Linux, un fichier `plotea.desktop` est également
écrit, à installer avec
`desktop-file-install --dir=~/.local/share/applications dist/plotea.desktop`.

Le fichier [plotea.spec](plotea.spec) pilote la construction ; il exclut les
modules Qt inutilisés (WebEngine, QML, Multimedia…), ce qui divise à peu près
par deux la taille du paquet.

### Depuis les sources

Python 3.10 ou plus récent est requis.

```bash
git clone <votre-depot> plotea
cd plotea
python -m venv .venv
```

Activez l'environnement :

```bash
source .venv/bin/activate
```

```powershell
.venv\Scripts\Activate.ps1
```

Puis installez et lancez :

```bash
pip install -e .
plotea
```

Sans installation, depuis le dossier du projet :

```bash
pip install -r requirements.txt
python -m plotea
```

### Notes par système

- **Linux** : installez aussi les bibliothèques système de Qt si elles
  manquent : `sudo apt install libxcb-cursor0 libxkbcommon-x11-0` (Debian /
  Ubuntu). Les polices Helvetica/Arial sont remplacées automatiquement par
  Nimbus Sans ou Liberation Sans ; pour un rendu identique aux revues,
  installez `fonts-liberation`.
- **macOS** : les raccourcis se font avec `⌘` (cmd) au lieu de `Ctrl` ; ils
  sont donnés plus bas pour [chaque système](#raccourcis). Pour construire
  l'application, les outils d'Apple doivent être utilisables : si `lipo` ou
  `git` réclament la licence de Xcode, acceptez-la avec
  `sudo xcodebuild -license`. Helvetica n'y existe que sous forme de
  collection système (`.ttc`), que matplotlib ne lit pas de façon fiable :
  Plotea emploie Arial, aux métriques identiques.
- **Windows** : Arial est utilisée à la place de Helvetica (métriques
  identiques). **Évitez les chemins très longs** : les DLL de Qt échouent à se
  charger au-delà de la limite Windows. Placez l'environnement virtuel dans un
  chemin court, par exemple `C:\venvs\plotea`.

---

### Nouvelles versions

Au premier lancement, un bandeau propose de vérifier une fois par jour s'il
existe une nouvelle version. Rien ne se fait sans votre accord, et rien
d'autre n'est envoyé qu'une simple demande à GitHub, la liste publique des
versions ; rien n'est téléchargé ni installé sans vous. Une version qui
corrige des calculs pouvant changer des résultats le signale. Menu
**Aide → Rechercher une mise à jour** à tout moment ; la vérification
quotidienne s'active et se coupe dans le même menu.

### Signaler un problème

**Aide ▸ Signaler un problème** prépare un ticket GitHub avec ce qui sert à
comprendre : versions, système, réglages du graphique à l'écran et dernières
erreurs. Le ticket est public : vos données n'y figurent jamais, et les noms
de fichiers, de session, de groupes et de colonnes reconnus sont masqués.
Tout s'affiche avant, et se corrige. Plotea n'envoie rien lui-même : il ouvre
la page dans votre navigateur, où vous validez. Sans compte GitHub, **Copier
le rapport** permet de l'envoyer autrement.

## Prise en main

1. **Fichier ▸ Jeux de données d'exemple** charge un jeu prêt à tracer, ou
   **Importer des données** (`Ctrl+O`, ou `⌘O` sur Mac) ouvre un CSV/Excel
   avec aperçu.
2. Dans le panneau **Mise en forme** à droite, choisissez le type de
   graphique, puis la colonne d'axe X, les colonnes de valeurs Y, et
   éventuellement une colonne de regroupement.
3. Choisissez la **thématique** de journal dans la barre d'outils.
4. Activez **Statistiques ▸ Comparaisons et annotations** pour obtenir les
   tests et les barres de significativité.
5. **Exporter la figure** : les boutons **Copier** (PNG dans le
   presse-papiers) et **Exporter** sont dans la barre d'outils principale. SVG
   ou PDF pour une soumission, PNG 600 dpi pour un document. Raccourcis :
   `Ctrl+Maj+C` pour copier et `Ctrl+E` pour exporter (`⇧⌘C` et `⌘E` sur Mac).

### Deux formats de données

**Format long** (recommandé) : une colonne décrit le groupe, une autre la
valeur. Choisissez la colonne dans « Grouper par » :

| Traitement | Viabilité |
|---|---|
| Contrôle | 100.01 |
| Contrôle | 102.69 |
| Drogue A | 82.14 |

**Format large** : une colonne par groupe. Cochez plusieurs colonnes dans
« Valeurs Y » :

| Sain | Tumeur | Métastase |
|---|---|---|
| 7.11 | 14.99 | 4.01 |
| 11.94 | 11.09 | 12.35 |

**Moyennes déjà calculées** : les chiffres d'un article, ou un tableau
Prism saisi en moyenne / SD / N. Une ligne par groupe :

| Régime | Moyenne | SD | n |
|---|---|---|---|
| Standard | 27.4 | 1.9 | 10 |
| Riche en graisses | 41.8 | 4.6 | 10 |

Une telle table est reconnue à ses noms de colonnes ; sinon, choisissez les
barres et cochez **Moyennes déjà calculées**. L'écart peut être un SD, un
SEM ou un IC 95 %. Les tests t, l'ANOVA (classique ou de Welch, à un ou deux
facteurs), Tukey et Dunnett donnent les mêmes p qu'avec les mesures. Les
tests de rangs, les tests appariés, la normalité et les valeurs aberrantes
demandent les mesures : Plotea le dit au lieu de les calculer. Exemple
« Résumés publiés (moyenne, SD, n) ».

Si l'article donne une **limite haute et une limite basse** (un intervalle,
des extrêmes), choisissez cet écart : les barres d'erreur vont exactement
jusque-là, même asymétriques. Ces limites ne disent pas le SD : les groupes
sont tracés, pas comparés.

Pour des courbes avec des écarts-types déjà calculés, cochez les colonnes
correspondantes dans **Colonnes d'erreur**, dans le même ordre que les
séries Y.

### Nombres ambigus et codes

« 1,234 » vaut 1.234 en France et 1234 aux États-Unis. Plotea se fie aux
autres valeurs du tableau (« 0,5 » suffit à trancher). Si rien ne tranche :

- à l'**import**, l'aperçu indique la valeur retenue ; le réglage
  **Décimale** permet de la changer avant d'importer ;
- au **collage** et dans **Convertir en numérique**, Plotea montre les deux
  valeurs possibles et demande laquelle est la bonne ;
- à la **saisie**, la barre d'état indique la valeur retenue.

Une colonne de codes à zéro initial (« 01 », « 02 ») reste du texte, pour que
les sujets gardent leur nom. S'il s'agit de nombres, comme des heures « 00 »,
« 05 », « 10 », faites un clic droit sur l'en-tête de la colonne, puis
**Convertir en numérique**.

### Quelle analyse choisir ?

Vous savez ce que vous avez fait, pas toujours quel test y correspond. Le
bouton **Quelle analyse choisir ?** (section Statistiques, ou menu
Graphique) pose quelques questions : quels facteurs avez-vous étudiés, les
mêmes sujets se retrouvent-ils d'un niveau à l'autre, la mesure est-elle une
quantité ou un score ? Plotea propose alors l'analyse, dit pourquoi, et la
met en place : ANOVA à deux facteurs, à mesures répétées, modèle mixte s'il
manque des mesures, modèle imbriqué pour plusieurs mesures par sujet, tests de
rangs pour des scores…

La réponse vient du plan de l'expérience, jamais de l'allure des données. La
table sert à compter et à prévenir : sujets incomplets, effectifs trop petits,
puits ou coupes d'un même animal comptés comme plusieurs (c'est l'animal qui
compte alors). Tout s'annule avec `Ctrl+Z` (`⌘Z` sur
Mac).

### Combien de sujets ?

Avant l'expérience : **Graphique** ▸ **Combien de sujets ?...** calcule le
nombre de sujets à prévoir, la puissance que donnent ceux dont vous disposez,
ou la plus petite différence qu'ils permettent de voir. Deux groupes ou plus,
sujets appariés, plusieurs mesures par sujet, proportions ; les sujets perdus
en route sont ajoutés.

- **La puissance est celle du test que Plotea recommande** (Welch,
  Games-Howell, Dunnett T3, Fisher...), un peu plus exigeant sur de petits
  groupes que le t de Student des calculateurs habituels.
- **L'écart-type** est repris du graphique affiché s'il en montre un, avec un
  rappel : estimé sur peu de sujets, il est souvent trop petit.
- **La différence** reste à vous : la plus petite qui aurait un intérêt, pas
  celle d'un essai précédent.
- **Copier la justification** donne la phrase attendue par un comité d'éthique
  ou une revue.

### Tests appariés

Le graphique **Avant/après** montre ce qu'un graphique en barres de deux
moyennes cache : une ligne relie les mesures de chaque sujet, et l'on voit si
tous ont évolué dans le même sens. Le test recommandé y est le t apparié ;
Wilcoxon et, au-delà de deux conditions, l'ANOVA à mesures répétées, le
modèle mixte ou Friedman se choisissent explicitement.

Un test apparié compare deux mesures du **même** sujet. Plotea a donc besoin
de savoir qui est qui :

- **Format long** - renseignez la colonne **Appariement** (sujet, patient,
  réplicat) dans la section Statistiques. Sans elle, Plotea refuse de calculer
  plutôt que de comparer des observations sans rapport.
- **Format large** - la ligne du tableau tient lieu d'appariement : la ligne 3
  de « Avant » et la ligne 3 de « Après » sont le même sujet.

Un sujet dont une des deux mesures manque est écarté de la comparaison ;
l'appariement des autres n'est pas décalé pour autant.

### Venir de Prism

La page [Passer de Prism à Plotea](docs/prism-vers-plotea.md) fait le tour
complet : où trouver chaque analyse de Prism, et ce qui manque encore.

**Fichier ▸ Importer des données** ouvre aussi les fichiers Prism `.pzfx`.
Chaque tableau de données devient une table Plotea, accompagnée du
graphique que Prism en aurait tiré quand Plotea sait le tracer :

| Tableau Prism | Dans Plotea |
|---|---|
| XY (réplicats ou moyenne / SD / N) | courbe, moyenne ± erreur |
| Colonnes | barres, une par groupe |
| Groupé | barres groupées (ligne × colonne) |
| Survie | courbes de Kaplan-Meier avec le log-rank |
| Contingence | barres empilées, test exact de Fisher ou khi² |
| Parties d'un tout | camembert, avec l'effectif et la part de chaque partie |
| Variables multiples | les données seules, pour l'instant |

Les valeurs exclues dans Prism sont laissées de côté, comme Prism le fait,
et comptées dans le message de fin d'import. Les graphiques et analyses de
Prism, enregistrés dans un format que seul Prism lit, ne sont pas repris.
Les fichiers `.prism` de Prism 10 doivent d'abord être enregistrés en
`.pzfx` depuis Prism.

### Transformations

**Données ▸ Transformer** (`Ctrl+M`, ou `⌘M` sur Mac) dérive une nouvelle
table sans jamais modifier l'originale : pourcentage du contrôle,
normalisation de 0 à 100, logarithmes, score z, soustraction de la ligne de
base, rapport à une colonne de référence, ou moyenne des réplicats avec SD,
SEM et n. L'aperçu montre le résultat avant validation, et la table produite
s'appelle `<source> [transformation]`.

### Figures composites

**Graphique ▸ Nouvelle figure composite** (`Ctrl+Maj+T`, ou `⇧⌘T` sur Mac)
crée un onglet qui assemble plusieurs graphiques sur une seule figure : grille
au choix, lettres A/B/C dans l'ordre des panneaux, axes X ou Y partageables.
Chaque panneau garde sa propre thématique, donc une courbe dose-réponse en
style Nature peut côtoyer un histogramme en style Cell. L'export vaut pour la
figure entière.

### Annuler / rétablir

`Ctrl+Z` et `Ctrl+Y` (`⌘Z` et `⌘Y` sur Mac) couvrent l'édition des données, la
mise en forme, la création et la suppression de graphiques, les
transformations et les figures composites. Une série de retouches rapprochées
compte pour une seule étape, comme dans un éditeur de texte.

### Enregistrement sûr et versions précédentes

Un enregistrement est écrit à côté du fichier, forcé sur le disque, relu,
et ne remplace l'ancien qu'une fois complet : un disque plein, un plantage
ou une coupure de courant laissent le fichier précédent intact. Un fichier
tenu un instant par un antivirus ou OneDrive est attendu plutôt que perdu.

Chaque enregistrement conserve la version qu'il remplace, dans le dossier de
Plotea et non à côté du projet : les 20 dernières, puis une par jour pendant
30 jours. **Fichier ▸ Versions précédentes** les liste et en ouvre une sans
toucher au fichier ; l'enregistrer la rétablit, et l'état qu'elle remplace
est conservé à son tour. Un projet renommé ou déplacé garde son historique,
et un fichier qui ne s'ouvre plus propose sa dernière version.

Un enregistrement long montre son avancement et peut être interrompu :
l'ancien fichier reste intact. Une table inchangée n'est pas réécrite.

### Concordance de deux méthodes (Bland-Altman)

Deux colonnes, une par méthode, une ligne par sujet : le graphique
**Bland-Altman** porte pour chaque sujet la différence des deux mesures en
fonction de leur moyenne, avec le biais et les limites d'agrément à 95 %
(biais ± 1,96 écart-type), et en option leurs intervalles de confiance et la
différence en pourcentage de la moyenne. L'exemple « Deux débitmètres »
reprend les données de l'article fondateur (Bland et Altman, *Lancet*,
1986).

### Cartes de chaleur

Une ligne par élément (gène, échantillon…) nommée par « Grouper par », une
colonne par condition cochée dans « Valeurs Y » - ou, en format long, les
lignes dans « Grouper par » et les colonnes dans « Sous-groupe ». Les cases
montrent les valeurs, le score z par ligne (l'usage pour l'expression
génique) ou par colonne, ou la corrélation entre colonnes (Pearson ou
Spearman) ;
lignes et colonnes peuvent être réordonnées par classification
hiérarchique pour rapprocher les profils semblables, et les arbres du
regroupement (dendrogrammes) sont dessinés le long de la matrice. Échelle divergente
centrée sur 0 pour les valeurs centrées, séquentielle sinon, lisibles par
les daltoniens ; cases manquantes en gris.

### Mesures répétées avec des trous (modèle mixte)

Une souris absente un jour, et l'ANOVA à mesures répétées l'écarte tout
entière. Le test **Modèle mixte** garde toutes ses mesures : indiquez la
colonne du sujet dans **Appariement**. Quand rien ne manque, il donne
exactement l'ANOVA à mesures répétées.

Avec deux facteurs (un traitement et un temps, par exemple), tracez des
barres avec « Grouper par » et « Sous-groupe » : le tableau donne l'effet de
chacun et leur interaction. Plotea lit dans les noms des sujets lequel des
deux facteurs est répété et l'écrit au-dessus des résultats ; si vos souris
sont numérotées 1, 2, 3 dans chaque groupe, précisez-le dans **Mêmes sujets
dans**. Il suppose que les mesures manquent au hasard. Exemple « Suivi
longitudinal ».

### Plusieurs mesures par sujet (données imbriquées)

Dix cellules d'une même souris ne valent pas dix souris : elles se ressemblent,
et les compter une à une multiplie les fausses découvertes. Dans **Plan
expérimental**, choisissez **Plusieurs mesures par sujet**, puis la colonne qui
nomme les **Sujets** (souris, culture, patient). Plotea compte alors les
sujets :

- la barre est la moyenne des sujets, les barres d'erreur et n sont les leurs ;
  sur le graphique, un gros point par sujet, ses mesures en petit derrière ;
- le test recommandé est le **modèle imbriqué**, qui tient compte du nombre de
  mesures de chacun ; les autres tests, choisis à la main, comparent les
  moyennes des sujets, et c'est ainsi que se traitent deux facteurs ;
- l'onglet des résultats dit quelle part de la variance vient des sujets : si
  elle est forte, ajoutez des souris plutôt que des cellules.

Si une colonne nomme des sujets mesurés plusieurs fois et que le plan ne le dit
pas, Plotea prévient. Exemple « Cellules par souris ».

### Tests multiples

Pour un protéome, un transcriptome ou une série de dosages : le graphique
**Volcan** fait un test par ligne entre deux conditions (t de Welch par défaut, de
Student ou apparié, Mann-Whitney),
corrige les p pour le nombre de lignes (Benjamini-Hochberg par défaut) et
colore celles qui restent significatives, au-delà d'un effet minimal si vous
en fixez un. Une ligne par gène et une colonne par réplicat, nommées `KO_1`,
`KO_2`, `WT_1`… ; ou, en format long, le gène dans « Grouper par » et la
condition dans « Sous-groupe ». Avec le t apparié, `KO_1` est comparé à
`WT_1`, `KO_2` à `WT_2` ; en format long, « Appariement » nomme le sujet.
Mann-Whitney demande assez de valeurs : à trois contre trois, il ne peut rien
montrer, et Plotea le dit. Le tableau complet est dans l'onglet **Tests
multiples** ; exemple « Protéome ».

### Parties d'un tout

Quelle part prend chaque catégorie : types cellulaires, génotypes, causes. Le
graphique **Parties d'un tout** les montre en camembert, en anneau ou en
barre empilée, avec le pourcentage, la valeur ou les deux. Une ligne par
partie, son nom dans « Grouper par » et sa valeur dans « Valeurs Y » ;
plusieurs colonnes font autant de graphiques côte à côte. Sans colonne de
valeurs, Plotea compte les lignes.

Si vos valeurs comptent des sujets, cochez **Ce sont des effectifs** : chaque
part reçoit son intervalle de confiance à 95 %, et **Comparer à une
répartition** la confronte à une théorie (9 : 3 : 3 : 1, ou des parts égales)
par un khi² d'ajustement, ou un test binomial exact pour deux parties. Sur
des pourcentages, ni l'un ni l'autre n'aurait de sens : Plotea ne les donne
pas. Exemple « Pois de Mendel ».

### Valeurs aberrantes

L'onglet **Aberrantes** du panneau Analyses signale, groupe par groupe, les
valeurs trop éloignées des autres. Dans la section **Statistiques** :

- **Grubbs** (par défaut) cherche une valeur à la fois : deux valeurs
  aberrantes voisines peuvent se cacher l'une l'autre ;
- **ROUT** (Motulsky et Brown, 2006), la méthode que Prism recommande, en
  trouve plusieurs ensemble ; **Q** est la part de fausses alertes acceptée,
  1 % par défaut.

Plotea signale et ne retire jamais rien : écarter une mesure est une décision
qui se justifie dans l'article, et pas seulement par un test.

### Comparer des courbes ajustées

Avec plusieurs séries (colonne « Grouper par », ou plusieurs colonnes Y) et
un modèle d'ajustement, la liste **Comparer** de la section Ajustement de
courbe pose la question : « logEC50 différent entre les séries ? », ou
« Une seule courbe pour toutes les séries ? ». La réponse est le test F des
sommes de carrés supplémentaires, celui de Prism : la même courbe avec ce
paramètre commun s'ajuste-t-elle nettement moins bien ? Il est calculé sur
chaque réplicat, et le résultat s'affiche sur la figure et dans l'onglet
Ajustements, avec la valeur de chaque série et la valeur commune.

### Survie avec plusieurs variables (régression de Cox)

Deux groupes de patients qui diffèrent aussi par l'âge ou le stade ne se
comparent pas par leurs seules courbes. Sur un graphique de **survie**,
cochez **Régression de Cox** et les covariables à prendre en compte : Plotea
donne le **rapport de risques** de chaque variable à autres variables égales,
son intervalle de confiance à 95 % et son p, dans l'onglet **Cox**. Un nombre
compte par unité, un texte par catégorie ; « Référence » choisit le groupe
auquel les autres sont comparés, et **Tracer ▸ Rapports de risques** dessine
le graphique en forêt des articles.

Le modèle suppose que chaque effet reste le même du début à la fin du suivi.
Plotea le vérifie (test de Grambsch et Therneau) et le dit quand une variable
s'en écarte ; « Stratifier par » lui donne alors son propre risque de base.
Il prévient aussi quand les événements sont trop peu nombreux, et refuse de
donner un chiffre qui n'existe pas (une catégorie sans aucun événement).
Exemple « Cohorte ajustée sur l'âge et le stade ».

### Dosage sur gamme étalon

ELISA, Bradford, BCA, qPCR : étalons et échantillons dans la même table XY,
comme dans Prism : la concentration des étalons en X, **la colonne X des
échantillons laissée vide**. Choisissez un modèle (4PL, droite…) dans
Ajustement de courbe et cochez **Doser les inconnues** ; deux colonnes
facultatives donnent le nom des échantillons et leur facteur de dilution.
Les réplicats d'un échantillon sont moyennés, la concentration lue sur la
courbe puis multipliée par la dilution, avec son IC 95 %, qui combine
l'incertitude de la courbe et la dispersion des mesures répétées de
l'échantillon (plus il y a de réplicats, plus il se resserre). Cette
dispersion est supposée constante sur la gamme ; quand elle augmente avec le
signal, comme souvent pour un ELISA, choisissez la **Pondération** 1/Y² :
les échantillons faibles y gagnent un intervalle juste et bien plus étroit.
Une gamme dissymétrique s'ajuste mieux par un 5PL. Rien n'est extrapolé : un
échantillon au-delà des étalons est rapporté « Au-dessus de la gamme
(> 1000) » ou « Sous la gamme (< 7.8) ». Résultats dans l'onglet **Dosage** ;
exemple « Dosage ELISA (gamme étalon) ».

### Aire sous la courbe

Sur une courbe, la section **Aire sous la courbe** calcule l'aire par la
méthode des trapèzes depuis Y = 0, la première valeur de chaque courbe
(aire incrémentale d'un test de tolérance au glucose) ou une valeur fixée :
aire nette, au-dessus et au-dessous de la ligne de base, pic (Cmax, Tmax),
erreur type de Bailer et IC 95 %. Avec une colonne de sujets (une souris,
un patient), chacun a son aire, et **Comparer les aires entre groupes** en
fait une table et un graphique en barres avec ses tests : les groupes
comparés sur les aires des sujets, comme il se doit. Exemple « Tolérance au
glucose ».

### Courbes ROC

Une colonne de diagnostic à deux valeurs (malade / sain) et une colonne par
marqueur - ou, comme dans Prism, deux colonnes de valeurs : les sains, puis
les malades. Le graphique **ROC** trace la sensibilité contre 100 % −
spécificité ; l'onglet **ROC** donne l'aire sous la courbe avec son IC 95 %
(DeLong) et sa p contre 0,5, le seuil optimal (indice de Youden) avec
sensibilité et spécificité et leurs intervalles de Wilson. Un marqueur plus
bas chez les malades est reconnu et lu à l'envers (« < 39,6 »). Des
marqueurs mesurés sur les mêmes patients sont comparés par le test de
DeLong pour courbes appariées. Exemple « Biomarqueurs diagnostiques ».

### Script Python

**Fichier ▸ Script Python** enregistre deux fichiers à garder ensemble : le
script, et un CSV des seules colonnes que la figure utilise. Le script
demande Python avec numpy, pandas, SciPy et matplotlib, pas Plotea :

```bash
python "Viabilité cellulaire.py"
```

Il lit le CSV, refait les tests, dessine la figure (PDF et PNG) et affiche
chaque résultat à côté de celui de Plotea. Tous les types de graphiques et
tous les tests sont repris. Les tests courants y sont écrits avec SciPy ;
quelques calculs plus longs (modèle mixte, Friedman exact, courbes ROC, aires)
sont les fonctions de Plotea, recopiées. Les commentaires suivent la langue de
l'interface.

Plotea exécute le script avant de l'enregistrer. S'il ne retrouvait pas un
résultat, vous en seriez averti. Une empreinte des données (SHA-256) signale
aussi, plus tard, un CSV modifié.

Ne sont pas repris, et le script le dit : l'axe Y interrompu, et la recherche
d'une place libre pour les noms du volcan. Le script refait un seul
graphique : pour une figure composite, exportez-les un par un.

### Plans à deux facteurs

Avec une colonne **Grouper par** et une colonne **Sous-groupe**, Plotea compare
les sous-groupes *à l'intérieur de chaque catégorie* (par exemple WT contre
Mutant à 0 h, puis à 6 h, puis à 24 h) et place les barres de significativité
au-dessus des paires concernées. Le tableau descriptif détaille les cellules
« catégorie / sous-groupe ».

L'onglet **ANOVA 2 facteurs** du panneau Analyses donne l'effet de chaque
facteur et leur interaction, avec sommes des carrés de type III - celles qui
conviennent aux plans déséquilibrés - F, p et eta² partiel.

### Raccourcis

| Windows et Linux | Mac | |
|---|---|---|
| `Ctrl+O` | `⌘O` | Importer des données |
| `Ctrl+Maj+O` | `⇧⌘O` | Ouvrir un projet |
| `Ctrl+S` | `⌘S` | Enregistrer le projet |
| `Ctrl+E` | `⌘E` | Exporter la figure |
| `Ctrl+Z` / `Ctrl+Y` | `⌘Z` / `⌘Y` | Annuler / rétablir |
| `Ctrl+T` | `⌘T` | Nouveau graphique |
| `Ctrl+Maj+T` | `⇧⌘T` | Nouvelle figure composite |
| `Ctrl+D` | `⌘D` | Dupliquer le graphique |
| `F2` | `F2` | Renommer le graphique |
| `Ctrl+M` | `⌘M` | Transformer les données |
| `Ctrl+Maj+C` | `⇧⌘C` | Copier la figure en PNG |
| `Ctrl+C` / `Ctrl+V` | `⌘C` / `⌘V` | Copier / coller dans le tableur |
| `Suppr` | `⌫` | Effacer les cellules sélectionnées |

Sur Mac, `⌘` est la touche cmd, `⇧` la touche Maj et `⌫` la touche effacer. Si
`F2` y règle la luminosité de l'écran, appuyez sur `fn` + `F2`.

---

## Utiliser le moteur sans interface

Tout le rendu est indépendant de Qt, donc scriptable :

```python
from matplotlib.figure import Figure
from plotea.core import demo, export, plotting
from plotea.core.plotspec import PlotSpec
from plotea.core.themes import get_theme

data = demo.viability()
spec = PlotSpec(plot_type="bar", group="Traitement", y=["Viabilité"],
                theme="Nature", ylabel="Viabilité (%)", stats_enabled=True)

figure = Figure(figsize=get_theme(spec.theme).figsize("single"))
info = plotting.render(figure, spec, data.df)

for comparison in info.comparisons:
    print(comparison.a, "vs", comparison.b, comparison.stars)

export.save_figure(figure, export.ExportOptions("figure.png", "PNG (raster)",
                                                dpi=600))
```

---

## Architecture

```
plotea/
  core/            moteur, sans aucune dépendance à Qt
    cells.py       ce que vaut une cellule : importée, tapée ou collée
    checked.py     réglages lus dans un fichier, vérifiés un à un
    guards.py      valeurs infinies, formules illisibles : dit, jamais fatal
    dataset.py     import CSV/Excel, nettoyage, remise en forme
    themes.py      thématiques de journaux (rcParams + palettes)
    plotspec.py    description sérialisable d'une figure
    plotting.py    rendu matplotlib de chaque type de graphique
    stats.py       tests, corrections de multiplicité, formatage des p
    fitting.py     modèles d'ajustement et bandes de confiance
    cox.py         régression de Cox et risques proportionnels
    parts.py       parties d'un tout, répartition attendue
    export.py      écriture SVG / PDF / EPS / PNG / TIFF
    script.py      la figure et ses tests en script Python autonome
    script_parts.py fonctions recopiées dans ces scripts
    project.py     format .plotea, styles enregistrés
    panel.py       figures composites et lettrage
    transforms.py  normalisation, logarithmes, % du contrôle...
    history.py     pile d'annulation par instantanés
    enums.py       clés machine et libellés affichés
    diagnostics.py journal des erreurs
    demo.py        jeux de données synthétiques
  i18n.py          langue de l'interface (le français est la langue source)
  locales/         traductions, un fichier JSON par langue
  resources/       icône de l'application, dessinée en code
  ui/              interface PyQt6
    main_window.py assemblage, menus, actions
    projects.py    ouvrir, enregistrer, copie de secours
    session.py     ce qui est retenu d'un lancement à l'autre
    editing.py     annuler / rétablir côté interface
    data_view.py   tableur éditable
    canvas.py      aperçu à la taille réelle
    inspector.py   panneau de mise en forme
    panel_editor.py éditeur de figure composite
    stats_view.py  tables de résultats
    dialogs.py     import / export / à propos
    style.py       feuille de style Qt (clair et sombre)
    widgets.py     icônes vectorielles et widgets réutilisables
```

`tools/make_icons.py` régénère `plotea.png` et `plotea.ico` à partir du dessin
vectoriel de `plotea/resources`, pour que la barre des tâches et le raccourci
du bureau ne divergent jamais.

### Langue et compatibilité des fichiers

Les options sont stockées sous forme de **clés** (`sem`, `holm`, `hill4_log`),
jamais avec leur libellé français. Changer la langue de l'interface ne casse
donc aucun fichier enregistré : un projet créé en français s'ouvre en anglais,
et inversement. À la lecture, une clé, un libellé
actuel ou un libellé d'une version antérieure sont tous acceptés : les anciens
projets migrent à l'ouverture, sans étape de conversion.

Le format `.plotea` est une archive zip : `project.json` (métadonnées et
graphiques) plus un CSV par table. Un projet reste donc lisible même sans
Plotea.

---

## Tests

La page [Validation statistique](docs/validation-statistique.md) dit, pour
chaque analyse, la méthode employée, sa référence (article, jeu de données
publié) et le test qui vérifie que Plotea la calcule correctement.

```bash
pip install -e ".[dev]"
pytest -m "not gui"         # série rapide, sans fenêtre : 1982 tests, ~2 min
pytest                      # 2424 tests, environ 8 minutes
pytest tests/test_anova.py  # une seule suite
pytest -k paired            # un seul sujet (les tests appariés)
```

La série rapide écarte les tests qui ouvrent une fenêtre de Plotea (marqués
`gui` automatiquement) : elle sert pendant le travail, la suite complète
avant chaque commit, et la CI lance toujours la suite complète.

| Suite | Couvre |
|---|---|
| `test_engine.py` | rendu de chaque type de graphique, 6 thématiques, ajustements, tous les formats d'export |
| `test_import.py` | CSV européens, séparateurs, encodages, classeurs Excel |
| `test_pzfx.py` | import Prism, vérifié sur de vrais fichiers Prism |
| `test_contingency.py` | Fisher, khi², odds ratio et risque relatif, vérifiés sur des résultats publiés |
| `test_flat_bars.py` | barres, boîtes et violons à l'horizontale : crochets à droite des valeurs, titres et limites qui suivent leur axe |
| `test_layout.py` | noms de groupes sans chevauchement, police du journal et texte éditable dans les fichiers exportés |
| `test_performance.py` | rien n'est calculé ni réécrit deux fois, et la moindre valeur changée l'est toujours ; enregistrement interrompu sans perte |
| `test_design.py` | choix guidé de l'analyse : chaque plan mène au test attendu et le lance vraiment ; réplicats d'un même sujet, réponses manquantes |
| `test_mixed.py` | modèle mixte : résultats publiés de R (pbkrtest, nlme), égalité avec l'ANOVA quand rien ne manque, fausses alertes et biais simulés |
| `test_power.py` | nombre de sujets et puissance : résultats publiés de G*Power, puissance annoncée contre des milliers d'expériences simulées et analysées par Plotea |
| `test_nested.py` | plusieurs mesures par sujet : exemple publié de Sokal et Rohlf, égalité avec le test t et l'ANOVA des moyennes, fausses alertes simulées, dessin, script et import Prism |
| `test_ranks.py` | Friedman et Spearman : p exact contre le dénombrement complet et les tables de 1937, corrections de Šidák |
| `test_multiple.py` | tests multiples (t, t apparié, Mann-Whitney) : chaque ligne contre SciPy, fausses découvertes simulées, volcan, 20 000 lignes |
| `test_fit_weights.py` | 5PL et pondération 1/Y² : équation de Prism, moindres carrés pondérés résolus à la main, couverture des dosages |
| `test_fit_names.py` | paramètres ajustés : « Bas » est le plateau inférieur, même quand la courbe descend, et c'est lui que l'on compare |
| `test_fit_compare.py` | comparaison de courbes, vérifiée contre l'analyse de covariance et sur son taux de fausses alertes |
| `test_methods.py` | paragraphe Méthodes : le test nommé est celui qui a tourné, les deux langues se correspondent |
| `test_paired.py` | avant/après : une ligne par sujet, t apparié recommandé, Wilcoxon au choix |
| `test_recommended.py` | test recommandé d'après le plan déclaré ; ANOVA de Welch et de Brown-Forsythe, Games-Howell et Dunnett T3 vérifiés par leurs identités et par simulation sous variances inégales |
| `test_bland_altman.py` | Bland-Altman : biais et limites de l'article de 1986 retrouvés |
| `test_heatmap.py` | cartes de chaleur : scores z, corrélation, regroupement, échelles |
| `test_silent_errors.py` | ce qui se trompait sans le dire : case d'effectif vide, faux effectifs, courbe que les points ne déterminent pas, tables de milliers de groupes, enregistrement de chaque type sur chaque exemple |
| `test_standard_curve.py` | dosage sur gamme étalon : 4PL résolu à la main, intervalle de prédiction inverse classique, dilutions, hors gamme |
| `test_auc.py` | aire sous la courbe : trapèzes, croisements de la ligne de base, erreur de Bailer, couverture simulée |
| `test_cox.py` | régression de Cox : sorties publiées de R (`survival`, `cox.zph`), exemple de Therneau résolu à la main, couverture et fausses alertes simulées, graphique en forêt |
| `test_parts.py` | parties d'un tout : pois de Mendel, khi² et binomial contre SciPy, intervalles de Wilson, dessin, import Prism |
| `test_roc.py` | courbes ROC : aire publiée de Hanley et McNeil, DeLong, Youden, Wilson, test apparié simulé |
| `test_columns_tables.py` | colonnes renommées, tables renommées, dupliquées, supprimées, exemples ouverts comme prévu |
| `test_table_switch.py` | chaque table retrouve son graphique, tableau affiché et données identiques |
| `test_broken_axis.py` | axe interrompu : deux parties, une seule légende, coupures impossibles refusées, figures composites |
| `test_stats_fixes.py` | barres groupées, tests appariés, valeurs manquantes |
| `test_anova.py` | ANOVA à deux facteurs, un même test pour toutes les paires |
| `test_advanced_stats.py` | Dunnett, ANOVA à mesures répétées, valeurs aberrantes (Grubbs ; ROUT face à l'exemple de ses auteurs et aux simulations publiées par GraphPad) |
| `test_validation.py` | descriptives, ANOVA et Tukey, corrections de Holm et de Benjamini-Hochberg contre leurs définitions et l'exemple publié de 1995 |
| `test_validation_page.py` | la page Validation statistique ne cite que des tests qui existent |
| `test_survival.py` | Kaplan-Meier et log-rank, vérifiés sur un essai publié |
| `test_transforms.py` | les neuf transformations et leur dialogue |
| `test_history.py` | annuler / rétablir |
| `test_undo.py` | chaque réglage des panneaux s'annule et se rétablit, seul ; un clic ne change rien d'autre, et une palette colore les séries |
| `test_panels.py` | figures composites, lettrage, persistance |
| `test_data_table.py` | tableur : saisie, presse-papiers, menus contextuels |
| `test_dialogs.py` | dialogues d'import, d'export et de transformation |
| `test_project_files.py` | ouverture et enregistrement des projets |
| `test_recovery.py` | copie de secours, abandons protégés, projets récents |
| `test_summary.py` | moyennes déjà calculées (moyenne, SD, n) : mêmes résultats qu'avec les mesures, refus de ce qui les demande |
| `test_modified_mark.py` | un projet est marqué modifié quand il a changé, et seulement alors |
| `test_safe_saving.py` | enregistrement tout ou rien (processus tué en pleine écriture), versions précédentes et leur conservation |
| `test_session.py` | icône, disposition mémorisée, dernier dossier |
| `test_right_results.py` | ajustements identiques quelle que soit l'unité (heures ou secondes, µmol/L ou mol/L), survie codée 0/1, 1/2 ou oui/non, pas d'ANOVA à deux facteurs avec une combinaison vide, corrections de p sans les comparaisons impossibles |
| `test_no_data_lost.py` | cellule rouverte sans perdre de chiffre, collage avec cases vides et colonnes en plus, import des « NA », « 01 » et « <0,01 », question posée quand « 1,234 » peut se lire de deux façons, table absente d'un projet, demande avant d'écraser un fichier, une copie de secours par fenêtre |
| `test_hostile_files.py` | projet abîmé ou piégé refusé ou réparé en le disant, archive qui sature la mémoire, fichier Prism avec DTD, valeurs infinies ou constantes, formule illisible, journal borné |
| `test_script.py` | script Python exporté : pour chaque type de graphique, test, modèle et correction, il s'exécute, retrouve les résultats de Plotea et dessine la même figure ; aucun réglage d'un projet n'y devient du code |
| `test_analysis_report.py` | rapport d'analyse : mêmes nombres que le panneau, données jointes conformes à leur empreinte, rien de ce qui doit rester dehors |
| `test_report.py` | signalement d'un problème : rien qui nomme l'étude ou la personne, rien de perdu si le lien est trop long |
| `test_updates.py` | nouvelles versions : accord demandé d'abord, une fois par jour, jamais de réseau dans les tests |
| `test_docs.py` | page Prism → Plotea : chaque libellé cité existe, liens valides, lacunes annoncées toujours vraies ; raccourcis du README donnés aussi pour Mac et bien ceux de Plotea |
| `test_speed.py` | rapidité : feuille de style posée une fois, avant les widgets ; série rapide sans fenêtre |
| `workflows/test_workflows.py` | parcours complets par l'interface (import, colonnes, couleurs, renommage, annulation, enregistrement, réouverture, en anglais) comparés à des oracles calculés directement sur le fichier |
| `workflows/test_invariance.py` | ordre des lignes, colonne inutile, style, enregistrement : aucun ne change un résultat, pour chaque exemple |
| `workflows/test_project_roundtrip.py` | un projet revient de son fichier à l'identique : groupes « NA », codes « 001 », nombres au bit près, tables homonymes |
| `test_startup.py` | démarrage de l'application, arguments, auto-test |
| `test_window_actions.py` | actions de la fenêtre : graphiques, onglets, export, styles |
| `test_debt.py` | clés vs libellés, journal d'erreurs, gros volumes |
| `test_feedback.py` | retours d'utilisation : bascule des types, accès à l'export, langue |
| `test_i18n.py` | français intact, anglais complet, choix de la langue |
| `test_release.py` | numéro de version unique, archives à distribuer, notes de version |
| `test_gui.py` | interface complète, bout en bout |

Les tests tournent hors écran (`QT_QPA_PLATFORM=offscreen`) et sans afficheur
matplotlib, donc ils passent en intégration continue. Le workflow
[.github/workflows/tests.yml](.github/workflows/tests.yml) les exécute sur
Linux, macOS et Windows, en Python 3.11 et 3.13, et sait aussi construire les
binaires autonomes des trois systèmes à la demande.

`test_stats_fixes.py` et `test_anova.py` comparent les p et les sommes des
carrés produits par l'application à des calculs faits à la main, et vérifient
que l'appariement résiste aux valeurs manquantes et à l'ordre des lignes.
Les sorties visuelles sont écrites dans `tests/_out/`.

---

## Licence

MIT - voir [LICENSE](LICENSE). Plotea n'est affilié ni à GraphPad, ni aux
revues dont les styles sont imités.
