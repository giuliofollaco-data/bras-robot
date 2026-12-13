"""Validation scientifique et visualisation de la cinématique directe (DH modifiée).

Ce script compare l'implémentation `fk_from_dh.forward` à l'oracle MuJoCo (`mj_forward`)
sur N = 10 000 configurations aléatoires + cas limites déterministes + une trajectoire
continue, et génère trois figures prêtes pour un rapport de projet.

Exécution depuis la racine du dépôt :
    uv run python kinematics/1_direct_kinematics/validate_fk_dh.py
"""

from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import kinematics.forward_kinematics.OLD.fk_from_dh as fk_from_dh


SEED = 42
N_SAMPLES = 10_000
N_TRAJ = 250
POS_THRESHOLD = 1e-9  # m (critère jalon 1.2)
ROT_THRESHOLD = 1e-9  # rad
LOG_FLOOR = 1e-17     # plancher pour l'affichage en log10 quand l'erreur vaut exactement 0

OUT_DIR = Path(__file__).resolve().parent / "figures"


def geodesic_rotation_error(R_pred: np.ndarray, R_ref: np.ndarray) -> float:
    """Erreur angulaire géodésique sur SO(3) (rad), numériquement stable près de 0."""
    R_err = R_pred.T @ R_ref
    sin_theta = 0.5 * np.linalg.norm(
        np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
    )
    cos_theta = 0.5 * (np.trace(R_err) - 1.0)
    return float(np.arctan2(sin_theta, cos_theta))


def eval_mujoco_ee(robot, q: np.ndarray, site_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Évalue la pose monde (position, rotation) du site effecteur dans MuJoCo."""
    robot.data.qpos[robot._arm_qpos] = q
    mujoco.mj_forward(robot.model, robot.data)
    return (
        robot.data.site_xpos[site_id].copy(),
        robot.data.site_xmat[site_id].reshape(3, 3).copy(),
    )


def draw_triad(ax, origin: np.ndarray, R: np.ndarray, scale: float = 0.035, alpha: float = 0.95):
    """Trace un repère orthonormé (X=rouge, Y=vert, Z=bleu) en 3D."""
    colors = ("#d62728", "#2ca02c", "#1f77b4")
    for k, color in enumerate(colors):
        vec = R[:, k] * scale
        ax.quiver(
            origin[0], origin[1], origin[2],
            vec[0], vec[1], vec[2],
            color=color, linewidth=1.6, arrow_length_ratio=0.25, alpha=alpha,
        )


def print_report(dh, pos_err, rot_err, edge_results, dt_fk_us, dt_mj_us):
    """Affiche les tableaux récapitulatifs (format Markdown) dans le terminal."""
    print("\n=== 1. Table DH modifiée extraite (SO-101, q = 0) ===\n")
    print("| Joint | alpha_{i-1} (rad) | alpha_{i-1} (deg) | a_{i-1} (mm) | d_i (mm) | theta_offset (rad) | theta_offset (deg) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, (alpha, a, d, theta) in zip(fk_from_dh.robot.joint_names, dh):
        print(
            f"| `{name}` | {alpha:+.6f} | {np.degrees(alpha):+8.3f} | "
            f"{a * 1e3:+8.3f} | {d * 1e3:+8.3f} | {theta:+.6f} | {np.degrees(theta):+8.3f} |"
        )

    print(f"\n=== 2. Validation statistique (N = {len(pos_err):,}, seed = {SEED}) ===\n")
    print("| Métrique | Médiane | Percentile 99 | Maximum | Seuil | Statut |")
    print("|---|---:|---:|---:|---:|:---:|")
    pos_ok = "PASS" if pos_err.max() < POS_THRESHOLD else "FAIL"
    rot_ok = "PASS" if rot_err.max() < ROT_THRESHOLD else "FAIL"
    print(
        f"| Erreur position $e_p$ (m) | {np.median(pos_err):.3e} | "
        f"{np.percentile(pos_err, 99):.3e} | {pos_err.max():.3e} | {POS_THRESHOLD:.0e} | {pos_ok} |"
    )
    print(
        f"| Erreur rotation $e_R$ (rad) | {np.median(rot_err):.3e} | "
        f"{np.percentile(rot_err, 99):.3e} | {rot_err.max():.3e} | {ROT_THRESHOLD:.0e} | {rot_ok} |"
    )

    print("\n=== 3. Cas limites déterministes ===\n")
    print("| Configuration | Erreur position (m) | Erreur rotation (rad) |")
    print("|---|---:|---:|")
    for label, ep, er in edge_results:
        print(f"| `{label}` | {ep:.3e} | {er:.3e} |")

    print("\n=== 4. Temps d'exécution moyen par évaluation ===\n")
    print(f"- `fk_from_dh.forward` : {dt_fk_us:.1f} µs / appel")
    print(f"- `mujoco.mj_forward`  : {dt_mj_us:.1f} µs / appel")
    print()


def make_figure_1_trajectory_3d(
    ws_points: np.ndarray,
    traj_fk_pos: np.ndarray,
    traj_fk_rot: np.ndarray,
    traj_mj_pos: np.ndarray,
    out_path: Path,
):
    """Figure 1 : Trajectoire 3D superposée (DH vs MuJoCo) + trièdres + espace de travail."""
    fig = plt.figure(figsize=(9.5, 7.2), dpi=300)
    ax = fig.add_subplot(111, projection="3d")

    # Nuage de points léger de l'espace de travail (sous-échantillonné pour la lisibilité)
    sub = ws_points[:2500]
    ax.scatter(
        sub[:, 0], sub[:, 1], sub[:, 2],
        s=2, c="#94a3b8", alpha=0.14, depthshade=False, label="Espace de travail (2 500 pts)",
    )

    # Trajectoires superposées
    ax.plot(
        traj_mj_pos[:, 0], traj_mj_pos[:, 1], traj_mj_pos[:, 2],
        color="#111827", linewidth=3.2, alpha=0.85, label="MuJoCo (`mj_forward`)",
    )
    ax.plot(
        traj_fk_pos[:, 0], traj_fk_pos[:, 1], traj_fk_pos[:, 2],
        color="#ef4444", linewidth=1.6, linestyle="--", label="FK DH modifiée (`forward`)",
    )

    # Trièdres orientés à quelques instants clés
    key_idx = np.linspace(0, len(traj_fk_pos) - 1, 7, dtype=int)
    for idx in key_idx:
        draw_triad(ax, traj_fk_pos[idx], traj_fk_rot[idx], scale=0.04)

    # Base du robot
    ax.scatter([0], [0], [0], s=55, c="#0f172a", marker="^", label="Origine `baseframe`")

    ax.set_title("Validation 3D : trajectoire et orientation de `gripperframe` (DH vs MuJoCo)", pad=14)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Échelle isométrique pour ne pas déformer la géométrie
    all_pts = np.vstack([sub, traj_fk_pos, np.zeros((1, 3))])
    center = 0.5 * (all_pts.max(axis=0) + all_pts.min(axis=0))
    radius = 0.52 * (all_pts.max(axis=0) - all_pts.min(axis=0)).max()
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.view_init(elev=22, azim=38)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_figure_2_error_distributions(pos_err: np.ndarray, rot_err: np.ndarray, out_path: Path):
    """Figure 2 : Histogrammes en log10 des erreurs de position et d'orientation (N = 10 000)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    specs = [
        (axes[0], pos_err, POS_THRESHOLD, "Erreur de position $e_p$ (m)", "#2563eb"),
        (axes[1], rot_err, ROT_THRESHOLD, "Erreur d'orientation géodésique $e_R$ (rad)", "#059669"),
    ]

    for ax, err, thresh, xlabel, color in specs:
        n_exact_zero = int(np.sum(err == 0.0))
        log_err = np.log10(np.maximum(err, LOG_FLOOR))

        ax.hist(log_err, bins=40, color=color, alpha=0.78, edgecolor="white", linewidth=0.5)
        med = np.log10(max(float(np.median(err)), LOG_FLOOR))
        mx = np.log10(max(float(err.max()), LOG_FLOOR))
        th = np.log10(thresh)

        ax.axvline(med, color="#111827", linestyle="-", linewidth=1.5, label=f"Médiane : {np.median(err):.2e}")
        ax.axvline(mx, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Max : {err.max():.2e}")
        ax.axvline(th, color="#f59e0b", linestyle=":", linewidth=1.8, label=f"Seuil : {thresh:.0e}")

        ax.set_xlabel(f"$\\log_{{10}}$({xlabel})")
        ax.set_ylabel("Nombre de configurations")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper center", fontsize=8.2, frameon=True)

        if n_exact_zero > 0:
            ax.text(
                0.03, 0.94,
                f"Zéros exacts : {n_exact_zero:,} (affichés à $10^{{{int(np.log10(LOG_FLOOR))}}}$)",
                transform=ax.transAxes, fontsize=7.8, verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cbd5e1"),
            )

    fig.suptitle(
        f"Distribution des erreurs FK (DH modifiée vs MuJoCo) — N = {len(pos_err):,} configurations aléatoires",
        fontsize=11.5, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure_3_trajectory_errors(
    t: np.ndarray,
    traj_pos_err: np.ndarray,
    traj_rot_err: np.ndarray,
    out_path: Path,
):
    """Figure 3 : Stabilité numérique de l'erreur le long d'une trajectoire continue q(t)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.4), sharex=True, dpi=300)

    ax1.semilogy(t, np.maximum(traj_pos_err, LOG_FLOOR), color="#2563eb", linewidth=1.4, label="$e_p(t)$")
    ax1.axhline(POS_THRESHOLD, color="#f59e0b", linestyle=":", linewidth=1.5, label=f"Seuil ({POS_THRESHOLD:.0e} m)")
    ax1.set_ylabel("Erreur position $e_p$ (m)")
    ax1.set_ylim(LOG_FLOOR * 0.5, POS_THRESHOLD * 10)
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="center right", fontsize=8.5)

    ax2.semilogy(t, np.maximum(traj_rot_err, LOG_FLOOR), color="#059669", linewidth=1.4, label="$e_R(t)$")
    ax2.axhline(ROT_THRESHOLD, color="#f59e0b", linestyle=":", linewidth=1.5, label=f"Seuil ({ROT_THRESHOLD:.0e} rad)")
    ax2.set_xlabel("Temps normalisé $t \\in [0, 1]$")
    ax2.set_ylabel("Erreur rotation $e_R$ (rad)")
    ax2.set_ylim(LOG_FLOOR * 0.5, ROT_THRESHOLD * 10)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(loc="center right", fontsize=8.5)

    fig.suptitle("Évolution de l'erreur numérique le long de la trajectoire articulaire $q(t)$", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    robot = fk_from_dh.robot
    site_id = robot.model.site("gripperframe").id

    # 1. Extraction du modèle DH à q = 0
    mujoco.mj_resetData(robot.model, robot.data)
    mujoco.mj_forward(robot.model, robot.data)
    axes, p_ee, R_ee = fk_from_dh.extract_from_mj()
    frame = fk_from_dh.frame_calculation(axes)
    dh = fk_from_dh.dh_table(axes, frame)

    # 2. Validation statistique sur N = 10 000 configurations aléatoires
    rng = np.random.default_rng(SEED)
    q_min, q_max = robot.joint_limits[:, 0], robot.joint_limits[:, 1]
    Q_rand = rng.uniform(q_min, q_max, size=(N_SAMPLES, len(dh)))

    pos_err = np.empty(N_SAMPLES)
    rot_err = np.empty(N_SAMPLES)
    ws_points = np.empty((N_SAMPLES, 3))

    t0 = time.perf_counter()
    fk_poses = [fk_from_dh.forward(q, axes, frame, dh, p_ee, R_ee) for q in Q_rand]
    t1 = time.perf_counter()

    mj_poses = [eval_mujoco_ee(robot, q, site_id) for q in Q_rand]
    t2 = time.perf_counter()

    for i, (T_fk, (p_mj, R_mj)) in enumerate(zip(fk_poses, mj_poses)):
        ws_points[i] = p_mj
        pos_err[i] = np.linalg.norm(T_fk[:3, 3] - p_mj)
        rot_err[i] = geodesic_rotation_error(T_fk[:3, :3], R_mj)

    dt_fk_us = (t1 - t0) / N_SAMPLES * 1e6
    dt_mj_us = (t2 - t1) / N_SAMPLES * 1e6

    # 3. Cas limites déterministes
    robot.reset()
    q_home = robot.qpos()
    edge_cases = [
        ("q = 0", np.zeros(len(dh))),
        ("home (keyframe)", q_home),
        ("butées min", q_min),
        ("butées max", q_max),
    ]
    edge_results = []
    for label, q in edge_cases:
        T_fk = fk_from_dh.forward(q, axes, frame, dh, p_ee, R_ee)
        p_mj, R_mj = eval_mujoco_ee(robot, q, site_id)
        edge_results.append((
            label,
            float(np.linalg.norm(T_fk[:3, 3] - p_mj)),
            geodesic_rotation_error(T_fk[:3, :3], R_mj),
        ))

    # 4. Trajectoire articulaire lisse dans les butées
    t = np.linspace(0.0, 1.0, N_TRAJ)
    mid = 0.5 * (q_min + q_max)
    amp = 0.42 * (q_max - q_min)
    freqs = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
    phases = np.array([0.0, 0.7, 1.4, 2.1, 0.4])
    Q_traj = mid + amp * np.sin(2.0 * np.pi * t[:, None] * freqs + phases)

    traj_fk_pos = np.empty((N_TRAJ, 3))
    traj_fk_rot = np.empty((N_TRAJ, 3, 3))
    traj_mj_pos = np.empty((N_TRAJ, 3))
    traj_pos_err = np.empty(N_TRAJ)
    traj_rot_err = np.empty(N_TRAJ)

    for i, q in enumerate(Q_traj):
        T_fk = fk_from_dh.forward(q, axes, frame, dh, p_ee, R_ee)
        p_mj, R_mj = eval_mujoco_ee(robot, q, site_id)
        traj_fk_pos[i] = T_fk[:3, 3]
        traj_fk_rot[i] = T_fk[:3, :3]
        traj_mj_pos[i] = p_mj
        traj_pos_err[i] = np.linalg.norm(T_fk[:3, 3] - p_mj)
        traj_rot_err[i] = geodesic_rotation_error(T_fk[:3, :3], R_mj)

    # 5. Assertions de validation et génération des figures
    assert pos_err.max() < POS_THRESHOLD, f"Erreur position trop élevée : {pos_err.max()}"
    assert rot_err.max() < ROT_THRESHOLD, f"Erreur rotation trop élevée : {rot_err.max()}"

    print_report(dh, pos_err, rot_err, edge_results, dt_fk_us, dt_mj_us)

    f1 = OUT_DIR / "fig1_trajectoire_3d.png"
    f2 = OUT_DIR / "fig2_distribution_erreurs.png"
    f3 = OUT_DIR / "fig3_erreur_trajectoire.png"

    make_figure_1_trajectory_3d(ws_points, traj_fk_pos, traj_fk_rot, traj_mj_pos, f1)
    make_figure_2_error_distributions(pos_err, rot_err, f2)
    make_figure_3_trajectory_errors(t, traj_pos_err, traj_rot_err, f3)

    print("Figures générées :")
    for p in (f1, f2, f3):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
