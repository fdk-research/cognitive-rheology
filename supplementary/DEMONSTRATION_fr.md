# Un temps de relaxation existe à l'échelle de l'individu — démonstration

Question : la persistance d'un état psychologique après un délai a-t-elle un temps caractéristique
**propre à la personne**, mesurable, distinct de ce que le bruit d'estimation fabrique ?

Règles suivies : items sur liste blanche ; axes temporels lus dans les données, jamais construits ;
un témoin nul pour chaque affirmation ; deux estimateurs sans rien en commun (`taulib.py`).
Scripts : `kossa.py`, `kossa_omega.py`, `fischer3.py`, `duo_indiv.py` + tests de permutation.

---

## A. Une personne en profondeur — Kossakowski (1 sujet, 1476 obs., 239 jours, 20 items)

| test | observé | témoin nul | lecture |
|---|---|---|---|
| τ de la personne | **7,2 h** (6 blocs × 20 items, 99 % estimables) | — | — |
| part de variance entre items | 0,27 | — | 73 % de la variance n'est pas l'item |
| part de variance entre blocs | 0,09 | — | le τ est le même à travers le temps, au premier ordre |
| temps mélangé : ω médian | 0,14 ; τ → 0,4 h (plancher) | réel : ω = 0,48, τ = 6,6 h | **sans structure temporelle, aucun τ ne survit** |
| τ simulé constant (7,2 h) | retrouvé à 6,8 h | — | l'estimateur recouvre ce qu'on lui donne |
| dispersion de τ entre blocs | 0,94 | 0,35 ± 0,03 à τ constant | **τ change au cours de l'étude** |
| dose (150 → 0 mg) vs τ par bloc | Spearman −0,64 | 6 blocs | τ s'allonge après le sevrage (5 → 4 → 14 → 15 → 6 → 12 h) — suggestif, 6 points |

## B. Quarante personnes — FISCHER (40 × 22 items × 3 blocs = 2640 cellules)

Décomposition de la variance de log τ. Témoin **simulé** : tout le monde a le même τ (30 h) sur ses
propres horodatages. Témoin **par permutation** : on mélange *qui est qui* dans chaque cellule bloc × item.

| | ML | AC1 | simulé τ unique | permutation |
|---|---|---|---|---|
| **personne** | **8,3 %** | **14,4 %** | 2,3 % | 1,6 ± 0,4 % → **z = 18,6** / 30,6 |
| **bloc dans la personne** | 7,5 % | 11,7 % | 2,6 % | 3,1 ± 0,5 % → **z = 8,3** / 16,1 |
| item | 1,4 % | 1,7 % | 0,9 % | — |
| témoin τ constant, bloc | 2,6 % | | | 3,0 % → z = −1,0 |

- **Les personnes diffèrent** par leur τ, très au-delà du bruit (z ≈ 19–31), par les deux estimateurs.
- **Le τ d'une personne change** d'une semaine à l'autre, au-delà du bruit (z ≈ 8–16) — et le témoin à
  τ constant ne montre aucun changement (z = −1), comme il se doit.
- **L'item ne compte presque pas** (1,4 %).

## C. Validité convergente

Deux estimateurs sans code ni modèle commun (Kalman-ML vs autocorrélation lag-1 sur écarts de 1–6 h) :
classement des personnes r = +0,28 (Spearman +0,29, n = 40). Stabilité du τ personne entre bloc 1 et
bloc 3 (semaines d'écart) : r = +0,26. Cohérence interne du τ personne sur les items (même période,
séries complètes) : **0,89**.

Lecture : τ est **capté** de façon très fiable à un instant donné (0,89), **change** réellement dans
le temps (B), et les deux méthodes s'accordent modestement sur qui est lent — un état lent, pas un trait figé.

## D. Le cas négatif — Duolingo (1075 sujets, items disjoints)

Pente d'oubli individuelle, moitiés d'items disjointes : r = +0,08 (SB 0,15). Témoin à délais mélangés :
r = +0,21 — **plus haut que le réel**. Aucun taux d'oubli individuel reproductible. La méthode sait dire non.

---

## Conclusion

**Oui, un τ individuel existe.** Chez une personne suivie 239 jours il vaut environ 7 h, se retrouve sur
88 % des cellules bloc × item, disparaît quand on détruit l'ordre temporel, et se recouvre en simulation.
Sur quarante personnes, les différences individuelles de τ dépassent le bruit de 19 à 31 écarts-types.

**Mais il n'est pas figé** : il varie à l'intérieur d'une personne presque autant qu'entre personnes.
C'est un état lent — ce qui explique des test-retest modestes sans aucune absence de signal.

**Trois conditions pour le mesurer**, toutes violées par la pratique courante :
1. un estimateur à vraisemblance exacte, pas une covariance binée (fiabilité 0,60 contre 0,09 en simulation) ;
2. une agrégation sur **plusieurs items** — un seul item donne 0,16, vingt-trois donnent 0,89 ;
3. lire ω avec τ : sans part de processus, le τ retourné n'est pas une mesure.

**Réserves.** Un seul sujet en A ; 40 personnes en B ; la relation à la dose repose sur 6 blocs ;
la validité convergente est modeste (0,28) et mérite un troisième estimateur.

---

## Complément — ω, et le troisième estimateur (`fischer_omega.py`, `kossa_omega2.py`, `tradeoff.py`, `vario2.py`, `third2.py`)

**ω** = σ²_processus / (σ²_processus + σ²_erreur) : la part de la variance d'une personne qui persiste d'une
occasion à la suivante. Fiabilité d'une mesure isolée, ordonnée à l'origine de l'autocorrélation
(ρ(Δ) = ω·e^(−Δ/τ)), et garde-fou : sur données à temps mélangé, ω tombe à 0,14 et le « τ » au plancher.

**ω est une propriété individuelle, plus stable que τ** (FISCHER, 2640 cellules) :

| | part personne (z, permutation) | stabilité 3 sem. | cohérence interne |
|---|---|---|---|
| ω | 5,8 % (z = 13) | **+0,39** | 0,77 |
| τ, plancher ω > 0,3 | 14,1 % (**z = 25**) | +0,17 | **0,87** |

De la paire (τ, ω), ω est le trait et τ l'état lent.

**Troisième estimateur : le variogramme** (toutes les paires, pépite / palier / portée ; palier fixé à la
variance, écarts ≤ 72 h). Validé d'abord : r(τ̂, τ) = 0,54, biais −0,06 (une première version sans palier
fixé a échoué — r = −0,03 — et a été écartée).

**Convergence entre personnes, ML vs variogramme : τ r = +0,74 (+0,86 avec plancher ω), ω r = +0,65 ;
médianes 9 h / 10 h.** Le lag-1 ne donnait que 0,28 parce qu'une seule corrélation ne sépare pas ω de τ.

**Anticorrélation ω–τ : lue contre le plancher d'artefact de chaque estimateur** (vérités indépendantes
simulées : ML −0,40, variogramme −0,56). Entre personnes : −0,35 et −0,52 — au plancher, **rien de réel**.
Entre items chez Kossakowski : −0,77 et −0,81 — au-delà du plancher, même sens, **gradient réel mais modeste**
(excès −0,25 à −0,37) : agitation, irritabilité propres et rapides ; estime de soi, culpabilité bruyantes et lentes.

**Conclusion renforcée.** Un τ individuel existe, discrimine les personnes à z = 25, est capté à 0,87 de
cohérence interne, et **deux méthodes sans rien en commun le mesurent au même endroit (r = 0,74–0,86)**.
Il est accompagné d'un ω, plus stable, qui conditionne sa lecture.

---

## Complément 2 — τ dépend-il de l'intervalle d'échantillonnage ? (`push.py`)

Kossakowski décimé (un enregistrement sur k), τ médian sur 20 items ; témoin : série simulée à τ = 7 h
sur les mêmes horodatages, décimée de même.

| intervalle | τ̂ ML réel | τ̂ vario réel | τ̂ ML témoin | τ̂ vario témoin |
|---|---|---|---|---|
| 2,0 h | 10,0 | 23,1 | 7,0 | 7,0 |
| 5,1 h | 26,4 | 36,6 | 6,6 | 6,9 |
| 10,3 h | 25,3 | 23,9 | 7,0 | 7,0 |
| 16,5 h | 43,2 | 18,9 | 6,1 | 8,3 |
| 22,3 h | 31,1 | 21,5 | 4,6 | 8,9 |

Les deux témoins restent plats : **la décimation ne biaise aucun des deux estimateurs.** Sur le réel, la
vraisemblance — dominée par les paires voisines — passe de 10 à 30–43 h quand on la prive de l'échelle rapide ;
le variogramme — qui pèse toutes les paires jusqu'à 72 h — lit d'emblée 20–25 h. **Ce n'est pas l'estimateur
qui dépend du protocole, c'est le processus qui a plusieurs échelles** (~7–10 h et ~20–40 h chez ce sujet).
Un τ publié sans son intervalle d'échantillonnage n'est pas interprétable — et deux études qui échantillonnent
différemment mesurent des composantes différentes du même système.

**Convergence chez une personne seule** (6 blocs × 20 items, ML vs variogramme) : par cellule r = 0,29,
par item 0,46, **par bloc moyenné sur 20 items 0,63** — même gradient psychométrique que sur FISCHER
(personne moyennée sur 22 items : 0,74–0,86).

*Note de méthode : une première exécution a rendu NaN pour tout le variogramme — `curve_fit` non importé,
l'erreur avalée par un `except Exception`. Corrigé ; l'exception ne couvre plus que les échecs d'ajustement.*

---

## Complément 3 — deux temps de relaxation chez une même personne (`twoscale_k.py`, `twoscale_k2.py`)

Vraisemblance exacte (Kalman, espacement irrégulier) sur les 239 jours de Kossakowski, item par item :
un OU + erreur (3 paramètres) contre deux OU + erreur (5 paramètres), emboîtés, Δ logL sur 2 ddl.

**Témoins, sur les grilles temporelles réelles**

| vérité simulée | Δ logL médian | récupéré |
|---|---|---|
| une échelle, 7 h | **0,0** (0,0–1,1) | — le test ne se déclenche pas à tort |
| deux échelles, 7 h + 30 h (rapport 4) | 1,0 | trop proches pour être séparées |
| deux échelles, **2 h + 31 h**, part 0,36 (apparié au réel) | **6,9** (3,7–8,7) | 2,4 h / 37 h / 0,31 |

**Réel, 20 items**

| | brut | moyennes de phase retirées |
|---|---|---|
| items où deux échelles gagnent (Δ > 3) | 17 / 20 | **15 / 20** |
| τ_rapide médian | 1,9 h | **1,9 h** |
| τ_lent médian | 30,8 h | **26,9 h** |
| part de variance lente | 0,36 | **0,35** |
| items avec τ_lent > 150 h | 4 | **0** |

Les quatre τ_lent de 180–783 h (irritable, agité, nerveux, méfiant) étaient le sevrage médicamenteux :
détrendés, ils tombent à 33–43 h. Tout le reste tient.

**Cohérence externe.** L'estimation à une échelle sous décimation allait de 10 à 26–43 h ; la composante
lente vaut 27–31 h. Le τ à une échelle (10 h) est le compromis pondéré de 2 h et 30 h.

**Conclusion.** Chez ce sujet, l'humeur relaxe sur **deux temps** — environ 2 h et environ 30 h, le second
portant un tiers de la variance du processus — établis par trois voies indépendantes et robustes au
retrait de la tendance. Un τ unique n'est pas faux, il est incomplet ; et il dépend de l'intervalle
d'échantillonnage précisément parce qu'il moyenne ces deux échelles selon les paires que le design lui donne.

---

## Complément 4 — les deux échelles chez les quarante personnes de FISCHER (`twoscale_f.py`, `twoscale_f_null.py`)

Ajustement **par personne, conjoint sur ses items** (mêmes deux τ, chaque item à sa propre échelle,
occasions complètes sur les items répondus à plus de 80 %) : 29 personnes retenues, 111 occasions médianes,
intervalle 4,3 h, fenêtre ~40 jours. Un OU + erreur contre deux OU + erreur, Δ logL sur 2 ddl.

**Puissance, mesurée sur les 29 grilles réelles, 3 répétitions**

| vérité simulée | personnes avec Δ > 3 | Δ > 6 | Δ médian |
|---|---|---|---|
| une échelle, 10 h | **0 / 29** (0, 0, 0) | 0 | 0,0 |
| deux échelles de Kossakowski, 2 + 30 h, part 0,36, **chez tout le monde** | 4,3 ± 0,5 / 29 | 0,3 | 1,0 |
| **réel** | **14 / 29** | **6** | **2,0** |

- Sous une seule échelle, **aucune** des 87 personnes simulées ne franchit 3 ; 14 réelles le font.
  Une échelle unique est rejetée pour la population.
- Le design est **peu puissant** : la structure de Kossakowski, donnée à tout le monde, n'est détectée que chez
  4 sur 29. Que 14 personnes réelles la dépassent signifie que la seconde échelle y est **plus fréquente ou plus
  marquée** que chez ce sujet — pas moins. 14 / 29 est un plancher de prévalence.
- Chez les 14 gagnantes : τ_rapide médian **2,3 h** (Kossakowski : 1,9 h — la composante rapide se réplique),
  τ_lent 69 h avec une part de 0,25 — valeur mal épinglée par 40 jours (une vérité de 60 h revient à 30 dans
  le témoin « séparable »). Ordre de grandeur : 30 à 70 h.
- Le τ à une échelle, ajusté conjointement, vaut 29,7 h — contre 9–12 h par item. Deux compromis différents
  du même processus à deux échelles, selon ce que l'estimateur pèse : la même chose que la décimation.

**Conclusion.** La structure à deux temps n'est pas propre au sujet de Kossakowski : elle est présente dans la
population de FISCHER, chez au moins la moitié des personnes, avec la **même échelle rapide (~2 h)** et une
échelle lente de l'ordre de la journée à trois jours. Pour l'épingler, il faut ce que Kossakowski a et que
FISCHER n'a pas : des mois de suivi.

---

## Complément 5 — l'échelle lente sur des mois : JANG (`jang_slow.py`, `jang_detr.py`)

Journal émotionnel **quotidien**, 6 items, 49 personnes ; 20 avec ≥ 120 jours complets (médiane 256 j).
À 24 h d'intervalle l'échelle rapide (~2 h) est invisible et se fond dans l'erreur ; seule l'échelle lente est en jeu.
Ajustement par personne, conjoint sur les 6 items, un OU + erreur.

**Témoins sur les grilles quotidiennes réelles** : τ = 50 h → retrouvé à 45 h (ω 0,69) ; 2 h + 50 h → 43 h retrouvé,
la composante rapide tombée dans l'erreur (ω 0,25) comme prévu ; τ = 12 h (sous le pas) → 10,5 h **avec ω = 1,00** :
la signature d'une non-identification, à lire comme telle et non comme une mesure.

**Réel, moyennes de 30 jours retirées** (les mois charrient une dérive, comme le sevrage chez Kossakowski :
brut, 7 personnes affichaient τ > 10 jours ; détrendé, aucune) :

| | valeur |
|---|---|
| τ_lent médian | **23 h** (1,0 j), IQR 14–30 h |
| ω | 0,64 |
| test-retest, 1ʳᵉ vs 2ᵉ moitié (des mois d'écart) | **r = 0,35** (n = 20), Spearman-Brown 0,52 |

L'échelle lente est bien là, de l'ordre de la journée — cohérente avec Kossakowski (27–31 h) et le bas de la plage
FISCHER — et c'est une **propriété de la personne stable sur des mois**, à 0,35–0,52. Trois jeux, trois
protocoles, la même seconde échelle.

---

## Complément 6 — deux jeux ouverts du catalogue openESM (`bailon.py`, `nepal.py`)

**Bailon 2020, CoVidAffect** (`DATASETS/BAILON_2020`) : 999 participants nominaux, dont **33 de cœur** (≥ 200 réponses sur ≥ 45 j),
étendue médiane 72 j, 313 observations, **3,5 h** d'intervalle — mais **deux items seulement** (valence, arousal),
donc une puissance par personne bien moindre que les 22 items de FISCHER. Ajustement conjoint sur les deux items.

| vérité simulée sur les 33 grilles réelles | Δ > 3 | Δ médian | retrouvé |
|---|---|---|---|
| une échelle, 10 h | **0 / 33** | 0,0 | 9,8 h |
| Kossakowski, 2 + 30 h (0,36), chez tout le monde | 7 / 33 | 1,3 | 1,9 / 30,7 h |
| séparable, 8 + 60 h | 8 / 33 | 1,3 | 5,5 / 44 h |
| **réel brut** | 10 / 33 | 1,5 | τ_rapide 1,6 h, τ_lent **225 h** — la tendance du confinement |
| **réel, blocs de 14 j retirés** | **6 / 33** | 0,2 | τ_rapide **1,3 h**, τ_lent **57 h**, part 0,31 |

Lecture : détrendé, 6 personnes sur 33 contre **7 attendues si tout le monde portait la structure de Kossakowski**, et
**0 attendue sous une seule échelle**. Bailon est compatible avec deux échelles partout, à la puissance qu'il a, et
**réplique l'échelle rapide** (1,3–1,6 h ; Kossakowski 1,9, FISCHER 2,3). Le τ à une échelle passe de 49 h à 6,5 h
avec le détrendage : un printemps de confinement domine toute estimation brute — avertissement pour tout ESM de
cette période.

**Nepal 2024** (`DATASETS/NEPAL_2024`) : 220 personnes sur 3,5 ans, mais les EMA ne sont répondus que **16 % des jours** —
écart médian **6 j** entre deux réponses. Témoin sur ses grilles : un τ de 24 h revient avec **ω = 1,00** (non identifié),
72 h à la limite, 10 et 30 jours retrouvés. **Nepal ne voit pas l'échelle d'une journée** ; il résout des échelles de dix
jours et plus — une éventuelle troisième échelle, hors de la question présente.

**Bilan des jeux ouverts.** Aucun ne réunit des dizaines de personnes, des mois, et deux heures. Bailon en approche le plus
près (33 personnes, 72 j, 3,5 h) mais avec deux items ; il confirme sans trancher. Le cahier des charges reste une étude
à concevoir : ~40 personnes, ≥ 3 mois, ≤ 2–3 h, ≥ 10 items d'affect, horodatages bruts.

---

## Audit 2 (2026-09-10) — neuf défauts, quatre invalidants, et les valeurs corrigées

| # | défaut | effet | correction |
|---|---|---|---|
| 1 | `ordinal/theta.py` : la vue sociale entrait avec sa **moyenne de personne** (r = 0,39 avec la moyenne de self-view) — confusion de niveau | **invalidant** | forçage intra-personne seul : θ = 0,01, intervalle [0,00 ; 0,05], θ = 0 à −0,2 → **couplage non résolu** |
| 2 | `nepal.py` : filtre de couverture sur grille pleine → `items = []`, r = 1,000 | invalidant (déjà écarté) | grille répondue à 16 %, écart 6 j → Nepal hors question |
| 3 | `fit_full` sans fenêtre d'admissibilité : 7 % de cellules à e^±25 portent 62 % de la variance | invalidant pour `fischer_omega` | fenêtre 0,85–6000 h : stabilité τ 0,01 → **0,24** ; convergence 0,74 → **0,81** |
| 4 | `duo_indiv.py` : Newton sans contrôle de convergence, nul > réel | invalidant (test) | sujets convergés : réel SB **0,28** contre nul 0,17 — taux d'oubli individuel **faible**, pas nul |
| 5 | profils de s_logτ / s_θ à ±1 unité près, s_θ au bord de grille | biaisant | « non résolu » maintenu ; « RESOLVED » retiré |
| 6 | plancher ω > 0,3 : sélection sur le partenaire d'artefact de τ | biaisant | **z = 25, 0,86, 0,887 retirés** ; valeurs fenêtrées non planchées : z = 18,5, r = 0,81, 0,83 |
| 7 | réels détrendés contre nuls bruts (Bailon, JANG) | biaisant, sens conservateur | à refaire à égalité de traitement avant publication |
| 8 | nul de `perb.py` conditionné sur le régresseur retardé | biaisant | non utilisé dans l'article |
| 9 | cosmétique : ré-exécution à l'import, n = 6, seuil « pinned » jamais atteint (le vrai drapeau est ω = 1) | — | — |

**Vérifié propre** : Kalman 1 et 2 états à 10⁻⁶ de la vraisemblance gaussienne exacte ; permutation dans bloc × item ; témoin à τ commun sur temps réels ; 17/20, 15/20, 1,9 h / 27–31 h, gain apparié 6,9 ; 14/29 contre 0/29 ; décimation (témoin généré une fois, décimé à l'identique) ; Bailon ; JANG ; seuils ordinaux ; imports des `exec()`.

**Valeurs à citer désormais (FISCHER, fenêtré, sans plancher)** : part personne de log τ **8,4 %** (z = 18,5), bloc-dans-personne 7,6 % (z = 8,7), item 1,5 % ; stabilité τ **0,24**, cohérence interne **0,83** ; ω : part personne 6,6 % (z = 13,8), stabilité 0,36, cohérence 0,78 ; convergence ML–variogramme **r = 0,81** (Spearman 0,82), ω 0,71 ; τ sur un item 0,17.

⚠️ **Pour le manuscrit viscoélastique** : la phrase ajoutée en §4.1 (« an ordinal measurement model … puts it lower still at θ = 0.05 … equilibrium weight of 5% … the defensible figure ») et le highlight n°5 (« holds 5% ») reposent sur le défaut 1. Sous forçage intra-personne, le modèle ordinal ne résout pas le couplage sur PILS. À reformuler — proposition à valider avant intégration.

**Défaut 7 résolu (`defect7.py`) — nuls détrendés comme le réel.** Bailon : une échelle 0/33, Kossakowski-chez-tous **1/33** (brut : 7/33) ; réel détrendé 6/33 — dépasse les deux à traitement égal. JANG : un τ vrai de 50 h revient à **31 h** sous détrendage de 30 j (−38 %), 2 + 50 h à 16 h ; le 23 h réel correspond donc à ~30–40 h sous-jacents, cohérent avec Kossakowski. Le détrendage coûte l'essentiel de la puissance contre une composante de 30 h : les comptes de prévalence sont des planchers.


---

## Complément 7 — la carte de puissance, refaite (`powermap.py`)

Fiabilité test-retest entre personnes d'un τ de personne (ML à une échelle, moyenné sur les items) entre deux enregistrements indépendants du même design ; vérité à deux échelles 2 h + 30 h, part lente 0,36, fiabilité d'item 0,7, dispersion de log τ_lent 0,6 ; 60 personnes × 3 répétitions par case, erreur-type affichée (la première carte, sans erreur-type, était du bruit — défaut 7 de l'audit 1).

| items | interval | span | occasions | test–retest reliability (± SE) |
|---|---|---|---|---|
| 6 | 3 h | 30 d | 160 | 0.37 ± 0.07 |
| 12 | 3 h | 30 d | 160 | 0.37 ± 0.02 |
| 12 | 1.5 h | 30 d | 320 | 0.55 ± 0.10 |
| 24 | 3 h | 40 d | 213 | 0.70 ± 0.07 |
| 6 | 3 h | 90 d | 480 | 0.63 ± 0.04 |
| 12 | 6 h | 90 d | 240 | 0.70 ± 0.03 |
| 12 | 3 h | 90 d | 480 | 0.81 ± 0.03 |
| 12 | 1.5 h | 90 d | 960 | 0.76 ± 0.07 |
| 24 | 3 h | 90 d | 480 | **0.88 ± 0.03** |
| 12 | 24 h | 180 d | 120 | 0.39 ± 0.06 |

**Lecture.** L'étendue d'abord : 30 j → 0,37 quel que soit le nombre d'items ; 90 j → 0,63–0,88. Les items ensuite : à 90 j, 6 / 12 / 24 items → 0,63 / 0,81 / 0,88. L'intervalle peu : 6 h (0,70) contre 3 h (0,81) à 90 j, et 1,5 h n'apporte rien de mesurable. Le quotidien n'est pas sauvé par la durée (0,39 à 180 j). Recommandation 5 de l'article réécrite : **trois mois, une douzaine d'items, quelques heures d'intervalle — dans cet ordre.**
