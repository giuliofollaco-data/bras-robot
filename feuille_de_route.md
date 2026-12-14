# Feuille de route — Robotique & IA sur SO-101

Positionnement cible : **Robot Learning Engineer / Recherche en robotique** (fondations solides en contrôle classique + apprentissage moderne, validés en simulation et sur matériel réel).

Principe directeur :
- **Chaque jalon** = porte théorique → implémentation → critère chiffré reproductible → trace portfolio (figure, tableau ou vidéo).
- **From scratch ciblé** : on code à la main les briques fondamentales qui démontrent la maîtrise (FK, Jacobienne, IK DLS/QP, PPO, BC/DAgger, Diffusion Policy minimale), et on s'appuie sur les standards de l'écosystème (`mj_jacSite`, `mink`, `CleanRL`, `LeRobot`) pour comparer, scaler et évaluer rigoureusement.
- Rythme cible : ~10 h/semaine (~30–34 semaines).

---

## Progression actuelle (au 13/12/2026)

- **Socle simulateur** : fait (scène MuJoCo SO-101 `new_calib`, API `SO101`, `ReachEnv` Gymnasium, 20 tests `pytest`).
- **P0 (Maths réduite)** : fait (`rodrigues.py`, `quat2mat.py`, labs).
- **P1 (Cinématique directe)** : **fait**
  - `1.1–1.2` (chaîne MJCF brute) : sauté (couvert par `1.3`).
  - `1.3` (**DH modifiée**) : **validé** (`kinematics/forward_kinematics/fk.py`, extraction automatique par perpendiculaire commune, erreur max `1.25e-15 m` et `3.92e-15 rad` sur `N = 10 000` configs vs `mj_forward`, `fig1`–`fig3` 300 DPI).
  - `1.4` (**Espace de travail & 5 DDL**) : **validé** (`workspace.py`, `export_workspace_figures.py`, `export_dof_analysis_figure.py`, `export_dexterous_workspace_figure.py`, `fig4`–`fig7`, `keep_intermediate=True` dans `forward()` pour réutilisation en P2/P3).
- **Prochain jalon** : `P2` (Jacobienne géométrique : `2.1` dérivation géométrique, puis `2.2` validation croisée).

---

## Bloc 1 — Contrôle classique (~13 sem.)

- **P0 Maths, version réduite** *(fait)* :
  `0.1` rotations $SO(3)$ · `0.2` Rodrigues & quaternions `(w, x, y, z)` · `0.3` $SE(3)$ & lecture MJCF · `0.4` vitesse angulaire ($\dot{R}R^T$, $v = \dot{\theta}\,\hat{z} \times (p - o)$).
- **P1 Cinématique directe** *(fait)* :
  - `1.3` DH modifiée + validation $N = 10\,000$ configs (`< 1e-9 m` atteint à `~1e-15 m`) *(fait)*.
  - `1.4` Analyse de l'espace de travail (volume atteignable, coupes 2D/3D) et caractérisation des **5 DDL contrôlés** sur la pose 6D (`keep_intermediate=True` dans `forward()` pour réutilisation en P2/P3) *(fait)*.
- **P2 Jacobienne** *(2 sem., en cours)* :
  - `2.1` Dérivation géométrique ($J_v, J_\omega$ depuis les axes $\hat{z}_i$ et origines $O_i$).
  - `2.2` Validation croisée : analytique vs différences finies vs `mj_jacSite` (`< 1e-6`).
  - `2.3` Singularités, décomposition SVD, analyse de la colonne `wrist_roll`.
  - `2.4` Ellipsoïdes et indice de manipulabilité (Yoshikawa) sur l'espace de travail.
- **P3 Cinématique inverse (IK)** *(5 sem.)* :
  - `3.1` Formulation 3D (position) vs 5D (position + orientation atteignable), redondance et pondération.
  - `3.2` IK numérique *from scratch* : transposée, pseudo-inverse, **DLS** (moindres carrés amortis / Levenberg-Marquardt adaptatif, SVD). *(IK analytique fermée sur 5DDL avec offsets volontairement écartée : peu transférable en industrie/labo.)*
  - `3.3` Gestion des contraintes : projection dans le noyau (tâches secondaires), respect des butées articulaires.
  - `3.4` **IK différentielle par QP** (formulation quadratique + comparaison à `mink` / Pink) — standard actuel en labo.
  - `3.5` Benchmark rigoureux sur **1 000 cibles** (taux de succès, itérations, temps de calcul, erreur résiduelle, figures reproductibles).
  - `3.6` Commande en boucle fermée (CLIK) et analyse de l'erreur statique.
- **P4 Commande & Manipulation scriptée** *(3 sem.)* :
  - `4.1` Génération de trajectoires lisses ($C^2$, profils trapézoïdaux / polynomiaux).
  - `4.2` Resolved-rate control ($\dot{q} = J^\dagger \dot{x}_{\text{ref}}$).
  - `4.3` Dynamique et actionneurs : modélisation PD saturé, compensation de gravité (`qfrc_bias`).
  - `4.4` **Pick-and-place scripté** : sert de **baseline** pour le RL (P6) et d'**expert** pour générer le premier dataset d'imitation (P7).

---

## Fiches détaillées — Jalons P0, P1 et P2

*Arbitrage guidé par le rythme cible (~10 h/sem.) : on investit uniquement sur ce qui est réutilisé en IK (P3), contrôle (P4) ou RL (P5+), et on écarte explicitement les développements académiques non rentables.*

### P0 — Outils mathématiques, version réduite *(fait · ~1 sem. / ~8–10 h)*

- **Attendus validés** :
  - `0.1–0.2` : opérateur antisymétrique $[\omega]_\times$, formule de Rodrigues (`rodrigues.py`), conversion quaternion unitaire `(w, x, y, z)` → $R \in SO(3)$ (`quat2mat.py`), validation croisée contre `mju_axisAngle2Quat` / `mju_quat2Mat` à précision machine.
  - `0.3–0.4` : matrices homogènes $T \in SE(3)$ et inversion analytique $T^{-1} = \begin{bmatrix} R^T & -R^T p \\ 0 & 1 \end{bmatrix}$, lecture des axes/repères MJCF, cinématique instantanée $\dot{R} = [\omega]_\times R$ et champ des vitesses d'une liaison rotoïde $v = \dot{\theta}\,\hat{z} \times (p - O)$.
- **Sujets à maîtriser pour la suite** :
  - Composition de rotations (repère fixe vs repère mobile), convention quaternion MuJoCo `(w, x, y, z)`.
  - Inversion rapide de $T \in SE(3)$ sans `np.linalg.inv`.
  - Expression de la vitesse linéaire d'un point rigide induite par une rotation autour d'un axe $(\hat{z}, O)$.
- **Skippé volontairement** :
  - Angles d'Euler (ZYZ, RPY) et singularités de gimbal lock (on travaille en matrices de rotation / quaternions / axe-angle).
  - Formalisme complet des groupes/algèbres de Lie ($\exp/\log$ sur $SE(3)$, adjointe $Ad_T$, Product of Exponentials) — non nécessaire avec DH modifiée + Jacobienne géométrique.

### P1 — Cinématique directe & espace de travail *(fait · ~1,5 sem. / ~12–15 h)*

- **Attendus validés** :
  - `1.3` **DH modifiée (Craig)** (`kinematics/forward_kinematics/fk.py`) : extraction automatique des axes/origines à $q = 0$ depuis `MjData`, placement des repères par perpendiculaire commune, construction de la table DH et des transformations constantes $T_{\text{world}\to 0}$, $T_{n\to ee}$. API réutilisable : `forward(q, dh, T0, T_ee, keep_intermediate=True)` retournant `(T, transforms)`.
  - **Validation chiffrée** (`validate_fk_dh.py`) : sur $N = 10\,000$ configurations aléatoires + cas limites (`q=0`, `home`, butées), erreur max `< 1e-9` exigée — atteinte à `1.25e-15 m` et `3.92e-15 rad`.
  - `1.4` **Espace de travail & 5 DDL** (`workspace.py`, scripts `export_*_figure.py`) : échantillonnage Monte-Carlo dans les butées, visualisation 3D + coupes 2D (`fig4`, `fig5`), caractérisation quantitative des **5 DDL contrôlés** (position 3D, tangage, roulis) vs **1 DDL couplé** (lacet horizontal lié à l'azimut de `shoulder_pan`) et espace de dextérité (`fig6`, `fig7`).
- **Sujets à maîtriser pour la suite** :
  - Convention DH modifiée : lien exact entre le repère $\{i\}$, l'axe $\hat{z}_i$ de l'articulation $i$ et son origine $O_i$.
  - Compréhension géométrique du déficit de 1 DDL du SO-101 (pourquoi une pose 6D arbitraire est en général inatteignable, ce qui conditionne l'IK 3D vs 5D en P3).
- **Skippé volontairement** :
  - `1.1–1.2` FK par parcours brut de l'arbre MJCF (couvert par l'extraction automatique en `1.3`).
  - Frontière analytique exacte du workspace / alpha-shapes volumétriques (le Monte-Carlo + coupes 2D suffit pour calibrer les cibles P3/P5).
  - Optimisation bas niveau (Numba/Cython) de `forward()` : 127 µs/appel suffit pour P2 ; on ne vectorisera que si P3/P5 crée un goulot mesuré.

### P2 — Jacobienne géométrique *(en cours · budget cible : 2 sem. / ~20 h)*

**Objectif** : disposer d'une Jacobienne géométrique `from scratch` validée contre MuJoCo et comprendre le comportement différentiel du SO-101 (singularités, rang, redondance, conditionnement) pour aborder l'IK (P3) sans zone d'ombre.

- **Découpage détaillé & budget temps** :
  - **`2.1` Dérivation & implémentation (~4 h)**
    - *Porte théorique* : dimensions de $J(q)$ pour 5 rotoïdes en tâche 6D, définition du twist spatial $[v_{ee}; \omega_{ee}]$ exprimé dans `world`, dérivation de la colonne $i$ ($J_{v,i}, J_{\omega,i}$) en fonction de $(\hat{z}_i, O_i, p_{ee})$, et identification exacte de l'indice dans `transforms` (issu de `forward(..., keep_intermediate=True)`) en DH modifiée.
    - *Attendu code* : module dédié (ex. `kinematics/jacobian/jacobian.py`) calculant $J(q)$ à partir de `fk.forward(..., keep_intermediate=True)` sans dupliquer la FK.
  - **`2.2` Validation croisée triple (~4 h)**
    - *Attendu* : valider $J_{\text{analytique}}(q)$ face à (1) **différences finies centrées** (dérivée de $p_{ee}$ pour $J_v$, et extraction du vecteur rotation infinitésimal pour $J_\omega$, avec choix justifié du pas $h$), et (2) **`mujoco.mj_jacSite`** sur `gripperframe` (gestion de `nv = 6` avec le joint `gripper` vs 5 DDL du bras).
    - *Critère chiffré* : sur $N = 1\,000$ configurations aléatoires (graine fixe) + cas limites (`q=0`, `home`, butées) :
      - vs `mj_jacSite` : erreur max $< 10^{-12}$ (même géométrie que `fk.py`).
      - vs différences finies centrées : erreur max $< 10^{-6}$.
    - *Livrable* : script de validation reproductible + test `pytest` intégré dans `tests/`.
  - **`2.3` Singularités, SVD & analyse de `wrist_roll` (~6 h)**
    - *Porte théorique* : décomposition $J = U \Sigma V^T$, interprétation des valeurs singulières $\sigma_i$, du conditionnement $\kappa(J) = \sigma_{\max}/\sigma_{\min}$, de l'image $\text{Im}(J)$, du noyau $\ker(J)$ et de la direction non commandable dans $\mathbb{R}^6$.
    - *Attendus sur le SO-101* :
      - Identifier et mesurer les **singularités physiques** (bras tendu au coude, effecteur sur l'axe vertical de `shoulder_pan`, alignement d'axes au poignet).
      - **Analyse ciblée de la colonne 5 (`wrist_roll`)** : contribution dans $J_v$ vs $J_\omega$ selon le décalage de `gripperframe` par rapport à l'axe $z_5$.
      - Comparer explicitement le système complet $J \in \mathbb{R}^{6\times 5}$ (rang max 5 : retrouver différentiellement le 6e DDL bloqué de `1.4` via le 6e vecteur de $U$) et la sous-matrice de position $J_v \in \mathbb{R}^{3\times 5}$ (rang max 3 : 2 DDL de redondance exploitables en P3.3).
    - *Critère chiffré* : tableau comparatif sur postures clés (nominale, coude tendu, axe épaule, butées) reportant $\sigma_1 \dots \sigma_5$, $\kappa(J)$, $\text{rang}(J)$, $\text{rang}(J_v)$.
  - **`2.4` Ellipsoïdes & indice de manipulabilité de Yoshikawa (~4–6 h)**
    - *Porte théorique* : construction géométrique de l'ellipsoïde des vitesses linéaires à partir de la SVD de $J_v$, et définition de l'indice de Yoshikawa (en résolvant le piège du cas rectangulaire $6 \times 5$ où $J J^T$ est structurellement singulière).
    - *Trace portfolio (2 figures 300 DPI max)* :
      1. Carte 2D de manipulabilité (Yoshikawa sur $J_v$ et/ou $1/\kappa$) dans un plan de coupe du workspace (ex. coupe sagittale $X$-$Z$ à $q_1 = 0$) mettant en relief zones optimales et frontières singulières.
      2. Ellipsoïdes de vitesses linéaires superposés sur 3–4 postures caractéristiques (nominale, proche frontière, repliée).
- **Sujets à maîtriser impérativement avant de passer à P3 (IK)** :
  - Conventions de repère de $J(q)$ (`world` vs `ee`, ordre $[v; \omega]$) et lien avec `mj_jacSite`.
  - Différence conceptuelle entre **Jacobienne géométrique** et **Jacobienne analytique** (et pourquoi la géométrique est préférée pour l'IK sur $SO(3)$).
  - Lecture complète d'une **SVD** : pourquoi $\sigma_{\min} \to 0$ fait diverger $\dot{q} = J^\dagger \dot{x}$ (motivation directe du DLS en P3.2) et rôle de $\ker(J_v)$ (tâches secondaires en P3.3).
  - Distinction entre tâche 6D sur-contrainte ($6 \times 5$, rang $\le 5$) et tâche 3D sous-contrainte ($3 \times 5$, redondance de degré 2).
- **Skippé volontairement en P2 (arbitrage budget 20 h)** :
  - **Jacobienne analytique** par dérivation symbolique d'angles d'Euler (inutile pour P3 ; maîtriser seulement la différence conceptuelle).
  - **Dérivée temporelle $\dot{J}(q, \dot{q})$** (requise en contrôle en accélération / dynamique opérationnelle, pas en IK cinématique P3 ni en resolved-rate P4.2).
  - **Dualité statique détaillée & ellipsoïdes d'efforts** (retenir $\tau = J^T F$ en concept, sans implémenter de simulation statique ni de figures dédiées).
  - **Calcul symbolique fermé de $\det(J^T J) = 0$** sur les 5 axes avec offsets du SO-101 (algèbre lourde non transférable ; la détection numérique par SVD + test des postures physiques suffit).
  - **Rédaction longue de rapport pendant P2** : limiter la trace à 2 figures 300 DPI + le tableau SVD ; réserver la rédaction synthétique à la fin du Bloc 1.

---

## Bloc 2 — Robot Learning (~18–20 sem.)

*Arbitrage assumé pour maximiser l'impact en labo : on code **from scratch** les algorithmes piliers (PPO, BC/DAgger, Diffusion Policy minimale) et on utilise les bibliothèques standards (`CleanRL`, `LeRobot`, `rliable`, `mjlab`) pour les baselines, le passage à l'échelle GPU et les VLA.*

- **P5 RL fondations sur `ReachEnv`** *(6 sem.)* :
  - `5.1` Formalisation MDP, normalisation obs/rewards, reward shaping par potentiel.
  - `5.2` **PPO from scratch** (PyTorch propre, reproductible), validé face à `CleanRL`.
  - `5.3` **SAC + HER** (récompenses éparses, standard manipulation) via `CleanRL`/implémentation légère.
  - `5.4` **Protocole d'évaluation scientifique** : $\ge 5$ graines, IQM et intervalles de confiance (`rliable`) — réflexe attendu en recherche.
  - `5.5` **Étude d'ablation clé** : espace d'action articulaire vs espace d'action cartésien (couplé à notre IK de P3).
- **P6 Manipulation RL & Sim2Real** *(4 sem.)* :
  - `6.1` Environnement `PickCube` (récompense dense vs éparse + HER).
  - `6.2` Comparaison chiffrée RL vs contrôleur scripté P4.4 (taux de succès, robustesse, fluidité).
  - `6.3` Entraînement massivement parallèle GPU (`MuJoCo Playground` / `mjlab`).
  - `6.4` **Domain Randomization** (masses, frictions, raideurs, latence, bruit de mesure) pour préparer le transfert réel.
- **P7 Imitation Learning, Diffusion & VLA** *(8 sem.)* :
  - `7.1` Pipeline de données au format **LeRobot Dataset** (démos issues de P4.4, puis téléopération réelle).
  - `7.2` **Behavior Cloning (BC) from scratch** : mise en évidence expérimentale de la dérive $O(T^2 \epsilon)$ (covariate shift), puis correction par **DAgger**.
  - `7.3` **Policies génératives** : **Diffusion Policy** minimale *from scratch* (architecture 1D-UNet/MLP conditionnée sur l'historique d'observations) + entraînement/comparaison **ACT** via `LeRobot`.
  - `7.4` **VLA & généralisation** : fine-tuning d'un modèle fondation (**SmolVLA** ou **$\pi_{0.5}$**) sur le dataset, suivi d'une **évaluation systématique hors distribution (OOD)** (nouvelles positions, éclairage, distracteurs, perturbations physiques).

---

## Piste H — Déploiement sur SO-101 réel (insérable dès réception du kit)

- `H0` Montage, calibration moteurs STS3215, téléopération (`LeRobot`).
- `H1` Garde-fous sécurité (butées, vitesses max) + déploiement de l'IK réelle (après P3).
- `H2` Identification système sim $\leftrightarrow$ réel (latence, gains PD, frictions) (après P4.3).
- `H3` Transfert **Sim2Real** d'une policy RL (après P6.4 + H2).
- `H4` Imitation / Diffusion / VLA sur le bras réel avec évaluation OOD (après P7).

---

## Piste C — Livrables Portfolio & Recrutement (en continu)

- **Dépôt lisible & reproductible** : README clair en anglais, scripts autonomes reproductibles (graines fixes) et résultats vérifiables sans sur-ingénierie.
- **Preuves visuelles** : figures 300 DPI (comme `figures/fig1–3` pour la FK), tableaux d'ablations, courtes vidéos propres (simulation + réel).
- **Communication technique** : 1 article technique synthétique par bloc (Bloc 1 : *From DH & QP-IK to Closed-Loop Control on SO-101* ; Bloc 2 : *Classical Control vs RL vs Diffusion/VLA on SO-101*), datasets & checkpoints publiés sur Hugging Face Hub.
- **Écosystème** : 1 contribution open source ciblée (`LeRobot` ou `mink`/MuJoCo).

---

## Parcours de lecture P0–P4 (Siciliano + références ciblées)

*L'extrait Siciliano couvre ch. 1–3 et ch. 4 jusqu'à ~p. 188.*
- `P0` : Siciliano §2.1–2.3, §2.5–2.7, §3.1 (p. 105).
- `1.3` : Siciliano §2.8.2 (p. 61–65), §2.9.1, §2.9.4 · Modern Robotics ch. 4 §4.1 + annexe C.
- `1.4` : Siciliano §2.10 (p. 83–88).
- `2.1` : Siciliano §3.1–3.2 (p. 105–116) · Modern Robotics §5.1.
- `2.2` : Doc `mink` « MuJoCo Basics » (convention de `mj_jacSite`).
- `2.3` : Siciliano §3.3–3.4 (p. 116–123).
- `2.4` : Siciliano §3.9 (p. 152–157) · Modern Robotics §5.4.
- `3.1` : Siciliano §3.6 (p. 128–132), §3.7.3 (p. 137–141).
- `3.2` : Siciliano §3.5 (p. 123–128, DLS p. 127), §3.7.1–3.7.2, §3.7.5 · Buss (*Introduction to Inverse Kinematics*, SVD/DLS) · Sugihara 2011, IEEE T-RO (LM adaptatif).
- `3.3` : Siciliano §3.5.1 (p. 124–127).
- `3.4` : Pink (S. Caron) doc IK + notes · doc `mink`.
- `3.5` : Haviland & Corke 2022 (*Manipulator Differential Kinematics Part 1*, arXiv 2207.01796, section Numerical IK).
- `3.6` : Siciliano §3.8 (p. 147–152).
- `4.3` : Siciliano ch. 7 (livre complet) ou Modern Robotics ch. 8.
