# Feuille de route — Robotique & IA sur SO-101

Positionnement cible : **Robot Learning Engineer / Recherche en robotique** (fondations solides en contrôle classique + apprentissage moderne, validés en simulation et sur matériel réel).

Principe directeur :
- **Chaque jalon** = porte théorique → implémentation → critère chiffré reproductible → trace portfolio (figure, tableau ou vidéo).
- **From scratch ciblé** : on code à la main les briques fondamentales qui démontrent la maîtrise (FK, Jacobienne, IK DLS/QP, PPO, BC/DAgger, Diffusion Policy minimale), et on s'appuie sur les standards de l'écosystème (`mj_jacSite`, `mink`, `CleanRL`, `LeRobot`) pour comparer, scaler et évaluer rigoureusement.
- Rythme cible : ~10 h/semaine (~30–34 semaines).

---

## Progression actuelle (au 09/12/2026)

- **Socle simulateur** : fait (scène MuJoCo SO-101 `new_calib`, API `SO101`, `ReachEnv` Gymnasium, 20 tests `pytest`).
- **P0 (Maths réduite)** : fait (`rodrigues.py`, `quat2mat.py`, labs).
- **P1 (Cinématique directe)** :
  - `1.1–1.2` (chaîne MJCF brute) : sauté (couvert par `1.3`).
  - `1.3` (**DH modifiée**) : **validé** (`kinematics/forward_kinematics/fk_from_dh.py`, extraction automatique par perpendiculaire commune, erreur max `1.22e-15 m` et `3.86e-15 rad` sur `N = 10 000` configs vs `mj_forward`, figures 300 DPI dans `kinematics/forward_kinematics/figures/`).
  - **Prochain jalon** : `1.4` (espace de travail & DDL contrôlés 5D vs 6D), puis `P2` (Jacobienne géométrique).

---

## Bloc 1 — Contrôle classique (~13 sem.)

- **P0 Maths, version réduite** *(fait)* :
  `0.1` rotations $SO(3)$ · `0.2` Rodrigues & quaternions `(w, x, y, z)` · `0.3` $SE(3)$ & lecture MJCF · `0.4` vitesse angulaire ($\dot{R}R^T$, $v = \dot{\theta}\,\hat{z} \times (p - o)$).
- **P1 Cinématique directe** *(en cours)* :
  - `1.3` DH modifiée + validation $N = 10\,000$ configs (`< 1e-9 m` atteint à `1e-15 m`) *(fait)*.
  - `1.4` Analyse de l'espace de travail (volume atteignable, coupes 2D/3D) et caractérisation des **5 DDL contrôlés** sur la pose 6D *(en sortant simplement `T0` et `T_ee` de `forward(q)` pour qu'elle reste réutilisable en P2/P3)*.
- **P2 Jacobienne** *(2 sem.)* :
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
