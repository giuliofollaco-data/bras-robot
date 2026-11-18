# Cinématique inverse — réservé à l'étape 2 (à coder par vous).

## Aide-mémoire : la classe `SO101`

Source : [so101_sim/robot.py](../so101_sim/robot.py).

```python
from so101_sim.robot import SO101
robot = SO101()
```

Unités : positions en **mètres**, angles en **radians**, temps en secondes.
Repère : x vers l'avant du bras, y vers sa gauche, z vers le haut (table à z = 0).
`shoulder_pan > 0` tourne le bras vers sa **droite**.

Les 5 articulations du bras, de la base vers la pince : `shoulder_pan`,
`shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`. La pince
(`gripper`) est à part : elle ne compte pas dans les 5 angles de l'IK.

### Cycle de simulation

| Appel | Retour | Rôle |
|---|---|---|
| `SO101(scene_path=DEFAULT_SCENE)` | instance | Charge la scène et met le bras en position de repos. |
| `reset()` | — | Remet le bras en position de repos (keyframe « home »). À appeler entre deux essais. La cible n'est pas déplacée. |
| `step(n=1)` | — | Avance la simulation de `n` pas physiques de 2 ms. **Indispensable** : sans lui, aucune consigne n'est exécutée. |
| `timestep` | `float` (propriété) | Durée d'un pas physique (s), soit 0.002. |

### Lire l'état du bras

| Appel | Retour | Rôle |
|---|---|---|
| `qpos()` | `(5,)` | Angles actuels des 5 articulations (rad). |
| `qvel()` | `(5,)` | Vitesses actuelles des 5 articulations (rad/s). |
| `joint_targets()` | `(5,)` | Consignes actuellement envoyées aux moteurs (rad). Peut différer de `qpos()` tant que le bras n'a pas fini de bouger. |
| `gripper_position()` | `(3,)` | Position (x, y, z) du bout de la pince (m), repère « gripperframe ». C'est le `f(q)` de l'IK. |
| `gripper_angle()` | `float` | Angle actuel de la pince (rad). |

Tous ces retours sont des **copies** : les modifier ne change rien dans la simulation.

### Commander le bras

| Appel | Retour | Rôle |
|---|---|---|
| `set_joint_targets(q)` | `(5,)` | Envoie 5 consignes d'angle (rad). Les valeurs hors limites sont ramenées dans les limites, et le tableau effectivement envoyé est renvoyé. Le bras ne bouge qu'après des `step()`. |
| `set_gripper(value)` | — | Consigne d'angle de la pince (rad), ramenée dans `gripper_limits`. Petit = fermée, grand = ouverte. |
| `open_gripper()` | — | Consigne la pince au maximum de son ouverture. |
| `close_gripper()` | — | Consigne la pince au minimum (fermée). |

### Limites et noms

| Attribut | Type | Rôle |
|---|---|---|
| `joint_names` | `list[str]` | Noms des 5 articulations, dans l'ordre des tableaux `(5,)`. |
| `joint_limits` | `(5, 2)` | `[min, max]` de chaque articulation du bras (rad). |
| `gripper_limits` | `(2,)` | `[min, max]` de la pince (rad). |

### La cible

| Appel | Retour | Rôle |
|---|---|---|
| `set_target(p)` | — | Place la sphère rouge en `p = (x, y, z)` (m). Elle n'a pas de physique : elle ne bouge que si on la déplace. |
| `target_position()` | `(3,)` | Position actuelle de la cible (m). |
| `distance_to_target()` | `float` | Distance (m) entre le bout de la pince et la cible. |

### Attributs bas niveau (MuJoCo)

Utiles si vous voulez aller au-delà de l'interface ci-dessus (Jacobienne
MuJoCo, par exemple). Pour le reste, préférez les méthodes.

| Attribut | Rôle |
|---|---|
| `model` | Le `mujoco.MjModel` : description statique (géométrie, limites, masses). |
| `data` | Le `mujoco.MjData` : état dynamique (positions, vitesses, consignes). |

Les attributs préfixés par `_` (`_arm_qpos`, `_arm_qvel`, `_arm_ctrl`,
`_gripper_ctrl`, `_gripper_qpos`, `_tip_site`, `_target_mocap`, `_home_key`)
sont des indices internes calculés à la création. Ils ne sont pas faits pour
être utilisés de l'extérieur.

### Constantes du module

| Nom | Valeur | Rôle |
|---|---|---|
| `DEFAULT_SCENE` | chemin vers `assets/scene.xml` | Scène chargée par défaut. |
| `ARM_JOINTS` | 5 noms | Articulations du bras, dans l'ordre. |
| `GRIPPER_JOINT` | `"gripper"` | Nom de l'articulation de la pince. |

### Boucle type d'un essai d'IK

```python
robot.reset()
robot.set_target(p)                    # cible (optionnel, pour le score/l'affichage)
robot.set_joint_targets(q)             # vos 5 angles
robot.step(500)                        # 1 s simulée, le temps d'arriver
robot.gripper_position()               # où est-on arrivé ?
robot.distance_to_target()             # à quelle distance de la cible ?
```
