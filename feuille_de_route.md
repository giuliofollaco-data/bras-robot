# Feuille de route — Robotique & IA sur SO-101 (version de référence pour le tutorat)
 
Doc complet : https://claude.ai/artifact/UNvEoZpKk6iD9CLyEGTTMH — établi le 14/11/2026.
Hypothèse : ~10 h/semaine, ~34 semaines. Chaque jalon = porte théorique → implémentation → critère chiffré → trace portfolio.
Principe : from scratch, puis comparé à la référence (mj_jacSite, mink, CleanRL/SB3, LeRobot).
 
## État au 14/11/2026
Socle sim fait (scène MuJoCo SO-101 new_calib, API SO101, ReachEnv Gymnasium, tests). FK actuelle = MuJoCo (site gripperframe), pas encore dérivée par l'élève. kinematics/ et rl/ vides. labs1.py : step(i) cumule 300 pas au lieu de 100.
Notes de l'élève : kinematics/notes.md contient une veille sur l'IK apprise (ANFIS, exemple MathWorks 2R avec plages restreintes pour unicité). Jalon optionnel proposé : 3.8 IK apprise, comparée au benchmark 3.6.
Profil : l'élève n'a jamais vu Rodrigues ni les quaternions (décision du 14/11 : Phase 0 réduite à l'essentiel, voir ci-dessous).
 
## Bloc 1 — Contrôle classique (~14 sem.)
- P0 Maths, version réduite (1 sem., ~8,5 h, décidée le 14/11/2026) : 0.1 matrices de rotation (lecture colonnes, Rx/Ry/Rz, composition repère fixe/mobile) · 0.2 axe-angle (Rodrigues, [ω] ↔ produit vectoriel) + quaternion minimal (encodage, quat→R, wxyz, q ≡ −q) · 0.3 SE(3) + lecture MJCF (body_pos/quat, ≠ ipos), exercice clé : poses monde du SO-101 à q = 0 vs xpos/xmat < 1e-12 · 0.4 vitesse angulaire (ṘRᵀ antisymétrique, v = θ̇ z × (p − o)).
  Exercices de validation E1–E5 : E1 papier rotations/composition · E2 Rodrigues vs mju_axisAngle2Quat+mju_quat2Mat · E3 quat→R vs mju_quat2Mat, q/−q · E4 chaîne MJCF à q = 0 · E5 ω par différences finies + oral sur θ̇ z × (p − o).
  Reporté juste-à-temps : torseurs/adjoint/exp SE(3) seulement si PoE choisi en 1.3 ; produit/log de quaternions en 3.1 si besoin ; convention de mj_objectVelocity/mj_jacSite en 2.2 ; Euler et Solà abandonnés.
- P1 FK (2 sem.) : 1.1 chaîne depuis MJCF · 1.2 FK produit de transformations, écart < 1e-9 vs site_xpos sur 10 000 q · 1.3 DH ou PoE · 1.4 espace de travail, DDL contrôlés de la pose 6D.
- P2 Jacobienne (2 sem.) : 2.1 dérivation géométrique · 2.2 analytique vs diff. finies vs mj_jacSite < 1e-6 · 2.3 singularités, SVD, colonne wrist_roll · 2.4 manipulabilité.
- P3 IK (6 sem.) : 3.1 formulation 3D/5D, redondance · 3.2 IK géométrique · 3.3 transposée, pseudo-inverse, DLS · 3.4 noyau, priorités, butées · 3.5 IK différentielle par QP, comparaison mink · 3.6 benchmark 1 000 cibles · 3.7 boucle fermée, erreur statique.
- P4 Commande (3 sem.) : 4.1 trajectoires · 4.2 resolved-rate · 4.3 dynamique, actionneur = PD saturé · 4.4 pick-and-place scripté (= expert pour P7, baseline pour P6).
## Parcours de lecture P0–P3 (pages du livre Siciliano ; l'extrait de l'élève couvre ch. 1–3 et ch. 4 jusqu'à ~p. 188, sans annexes ni ch. 7)
Siciliano = colonne vertébrale ; compléments lus après la section Siciliano du même jalon.
- P0 réduite : Siciliano §2.1–2.3, §2.5, §2.6, §2.7, §3.1 (début p. 105). §2.4 Euler sauté. Solà abandonné.
- 0.3 (torseurs) : Modern Robotics ch. 3 §3.2–3.3, seulement si PoE en 1.3
- 1.1–1.2 Siciliano §2.8.1 (p. 60–61)
- 1.3 Siciliano §2.8.2 (p. 61–65), §2.9.1, §2.9.4 · Modern Robotics ch. 4 §4.1 + annexe C
- 1.4 Siciliano §2.10 (p. 83–88)
- 2.1 Siciliano §3.1–3.2 (p. 105–116) · Modern Robotics §5.1
- 2.2 Doc mink « MuJoCo Basics » (convention de mj_jacSite)
- 2.3 Siciliano §3.3–3.4 (p. 116–123)
- 2.4 Siciliano §3.9 (p. 152–157) · Modern Robotics §5.4
- 3.1 Siciliano §3.6 (p. 128–132), §3.7.3 (p. 137–141)
- 3.2 Siciliano §2.12 (p. 90–100), surtout §2.12.1 et §2.12.4
- 3.3 Siciliano §3.5 (p. 123–128, DLS p. 127), §3.7.1–3.7.2, §3.7.5 · Buss, survey IK (SVD) · Modern Robotics §6.2 · Sugihara 2011, IEEE T-RO (LM adaptatif)
- 3.4 Siciliano §3.5.1 (p. 124–127)
- 3.5 Pink (S. Caron) doc IK + notes · doc mink
- 3.6 Haviland & Corke 2022, Manipulator Differential Kinematics Part 1 (arXiv 2207.01796), section Numerical IK
- 3.7 Siciliano §3.8 (p. 147–152)
- P4.3 dynamique : Siciliano ch. 7 (livre complet) ou Modern Robotics ch. 8
## Bloc 2 — Apprentissage (~20 sem.)
- P5 RL from scratch (8 sem.) : 5.1 MDP de ReachEnv · 5.2 shaping par potentiel · 5.3 REINFORCE · 5.4 PPO vs CleanRL/SB3 · 5.5 SAC + HER · 5.6 ≥5 graines, IQM, rliable · 5.7 action cartésienne via IK vs articulaire.
- P6 Manipulation RL (4 sem.) : 6.1 PickCube · 6.2 RL vs script · 6.3 GPU (MuJoCo Playground 1.0 ou mjlab, GPU cloud) · 6.4 randomisation de domaine.
- P7 Imitation et VLA (8 sem.) : 7.1 données LeRobot Dataset · 7.2 BC, borne O(T²ε) · 7.3 DAgger · 7.4 vision · 7.5 ACT · 7.6 diffusion/flow matching · 7.7 fine-tuning SmolVLA/π0.5 · 7.8 évaluation sous perturbation · 7.9 veille (world models, reward models).
## Piste H — SO-101 réel (insérable, kit leader + follower)
H0 montage/calibration/téléop (dès réception) · H1 garde-fous + IK réel (après P3) · H2 identification système (après P4.3) · H3 sim2real RL (après P6.4 + H2) · H4 imitation réelle (après P7).
 
## Piste C — Carrière (continu)
README anglais + CI · 1 article par bloc · datasets/checkpoints sur HF Hub · 1 contribution open source · réseau (LeRobot, écosystème parisien) · préparation entretiens. Positionnement : robot learning engineer avec fondations en contrôle.
 
## Progression
Phase de cadrage en cours : l'élève demande des explications de phases, pas de micro-tâches pendant le cadrage. Jalon de départ : 0.1 (version réduite).
 