"""Export haute résolution (300 DPI) de la planche d'analyse des 5 DDL du SO-101.

Illustre géométriquement et quantitativement la partition entre :
  - les 5 DDL indépendamment contrôlables (position 3D, tangage, roulis),
  - et le 6e DDL (lacet dans le plan horizontal) structurellement couplé à l'azimut de J1.

Génère :
  - `kinematics/forward_kinematics/figures/fig6_analyse_5ddl.png`

Exécution depuis la racine du dépôt :
    uv run python -m kinematics.forward_kinematics.export_dof_analysis_figure
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from kinematics.forward_kinematics.fk import forward, init_fk
from kinematics.forward_kinematics.workspace import random_configuration
from so101_sim.robot import SO101


SEED = 42
N_SAMPLES = 200_000
TARGET_P = np.array([0.25, 0.00, 0.15])
BALL_RADIUS = 0.030  # 30 mm autour de p*
OUT_DIR = Path(__file__).resolve().parent / "figures"


def _fmt_int_fr(n: int) -> str:
    """Formate un entier avec espace fine française (ex. 200 000)."""
    return f"{n:,}".replace(",", "\u202f")


def _wrap_pi(angle: np.ndarray) -> np.ndarray:
    """Ramène un angle (en radians) dans ]-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def get_j1_xy(robot: SO101) -> np.ndarray:
    """Retourne les coordonnées (x1, y1) de l'axe vertical de shoulder_pan (J1)."""
    model = robot.model
    data = mujoco.MjData(model)  # type: ignore
    mujoco.mj_resetData(model, data)  # type: ignore
    mujoco.mj_forward(model, data)  # type: ignore
    j1_id = model.joint("shoulder_pan").id
    return data.xanchor[j1_id, :2].copy()


def sample_poses(config: np.ndarray, dh, T0, Tee) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Évalue la FK sur N configurations et retourne (pos, x_ee, y_ee) de forme (N, 3)."""
    n = config.shape[0]
    pos = np.empty((n, 3))
    x_ee = np.empty((n, 3))
    y_ee = np.empty((n, 3))

    for i in range(n):
        T = forward(config[i], dh, T0, Tee)
        pos[i] = T[:3, 3]
        x_ee[i] = T[:3, 0]
        y_ee[i] = T[:3, 1]

    return pos, x_ee, y_ee


def compute_orientation_angles(
    pos: np.ndarray,
    x_ee: np.ndarray,
    y_ee: np.ndarray,
    j1_xy: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calcule azimut position, lacet, tangage et roulis de l'effecteur (en degrés)."""
    dx = pos[:, 0] - j1_xy[0]
    dy = pos[:, 1] - j1_xy[1]
    rho_j1 = np.hypot(dx, dy)
    psi_pos = np.arctan2(dy, dx)

    xh_norm = np.hypot(x_ee[:, 0], x_ee[:, 1])
    psi_ee = np.arctan2(x_ee[:, 1], x_ee[:, 0])
    pitch = np.arctan2(x_ee[:, 2], xh_norm)

    # Roulis autour de x_ee par rapport à l'horizontale :
    # h = (z_w x x_ee) / ||z_w x x_ee|| = (-x_ee_y, x_ee_x, 0) / xh_norm
    safe_xh = np.where(xh_norm > 1e-8, xh_norm, 1.0)
    h = np.column_stack((-x_ee[:, 1] / safe_xh, x_ee[:, 0] / safe_xh, np.zeros_like(safe_xh)))
    u = np.cross(x_ee, h)
    roll = np.arctan2(np.einsum("ij,ij->i", y_ee, u), np.einsum("ij,ij->i", y_ee, h))

    # Écart angulaire entre lacet de l'outil et azimut radial (modulo pi)
    delta_yaw = _wrap_pi(psi_ee - psi_pos)
    delta_yaw_mod_pi = _wrap_pi(2.0 * delta_yaw) * 0.5  # dans [-pi/2, pi/2]

    return {
        "rho_j1": rho_j1,
        "xh_norm": xh_norm,
        "psi_pos_deg": np.degrees(psi_pos),
        "psi_ee_deg": np.degrees(psi_ee),
        "pitch_deg": np.degrees(pitch),
        "roll_deg": np.degrees(roll),
        "delta_yaw_deg": np.degrees(delta_yaw),
        "delta_yaw_mod_pi_deg": np.degrees(delta_yaw_mod_pi),
    }


def export_fig6_dof_analysis(
    pos: np.ndarray,
    x_ee: np.ndarray,
    angles: dict[str, np.ndarray],
    j1_xy: np.ndarray,
    out_path: Path,
) -> None:
    """Génère la planche 1x3 (300 DPI) d'analyse des 5 DDL du SO-101."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), dpi=300)
    ax_yaw, ax_field, ax_pr = axes

    # -------------------------------------------------------------------------
    # (a) Couplage lacet effecteur vs azimut radial de la position
    # -------------------------------------------------------------------------
    valid = (angles["rho_j1"] > 0.08) & (angles["xh_norm"] > 0.25)
    idx_valid = np.flatnonzero(valid)
    # Sous-échantillonnage régulier pour la lisibilité du nuage
    rng_plot = np.random.default_rng(SEED)
    sub = rng_plot.choice(idx_valid, size=min(18_000, len(idx_valid)), replace=False)

    psi_p = angles["psi_pos_deg"][sub]
    psi_e = angles["psi_ee_deg"][sub]
    forward_branch = np.abs(angles["delta_yaw_deg"][sub]) <= 90.0

    # Droites théoriques y = x et y = x +- 180°
    grid_deg = np.linspace(-180, 180, 361)
    ax_yaw.plot(grid_deg, grid_deg, color="#1e293b", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax_yaw.plot(grid_deg[grid_deg <= 0], grid_deg[grid_deg <= 0] + 180, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)
    ax_yaw.plot(grid_deg[grid_deg >= 0], grid_deg[grid_deg >= 0] - 180, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)

    ax_yaw.scatter(
        psi_p[forward_branch], psi_e[forward_branch],
        s=1.2, alpha=0.28, color="#2563eb", edgecolors="none", rasterized=True,
        label=r"Branche avant ($\psi_{\mathrm{ee}} \approx \psi_{\mathrm{pos}}$)",
    )
    ax_yaw.scatter(
        psi_p[~forward_branch], psi_e[~forward_branch],
        s=1.2, alpha=0.28, color="#ea580c", edgecolors="none", rasterized=True,
        label=r"Branche repliée ($\psi_{\mathrm{ee}} \approx \psi_{\mathrm{pos}} \pm 180^\circ$)",
    )

    std_deg = float(np.std(angles["delta_yaw_mod_pi_deg"][valid]))
    p95_deg = float(np.percentile(np.abs(angles["delta_yaw_mod_pi_deg"][valid]), 95))
    std_str = f"{std_deg:.1f}".replace(".", "{,}")
    p95_str = f"{p95_deg:.1f}".replace(".", "{,}")
    ax_yaw.text(
        0.04, 0.95,
        f"Écart résiduel (mod $180^\\circ$) :\n$\\sigma = {std_str}^\\circ$  |  P95 $= {p95_str}^\\circ$",
        transform=ax_yaw.transAxes,
        va="top", ha="left", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )

    ax_yaw.set_xlim(-180, 180)
    ax_yaw.set_ylim(-180, 180)
    ax_yaw.set_xticks([-180, -90, 0, 90, 180])
    ax_yaw.set_yticks([-180, -90, 0, 90, 180])
    ax_yaw.set_aspect("equal", adjustable="box")
    ax_yaw.set_xlabel(r"Azimut position $\psi_{\mathrm{pos}}$ ($^\circ$)")
    ax_yaw.set_ylabel(r"Lacet axe d'approche $\psi_{\mathrm{ee}}$ ($^\circ$)")
    ax_yaw.set_title("(a) Couplage du lacet à l'azimut (1 DDL contraint)", fontsize=10.2, pad=8)
    ax_yaw.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax_yaw.legend(loc="lower right", fontsize=7.6, markerscale=4.0, frameon=True, framealpha=0.92)

    # -------------------------------------------------------------------------
    # (b) Champ radial des axes d'approche projetés dans le plan (X, Y)
    # -------------------------------------------------------------------------
    above = pos[:, 2] >= 0.0
    sub_bg = rng_plot.choice(np.flatnonzero(above), size=min(25_000, int(above.sum())), replace=False)
    ax_field.scatter(
        pos[sub_bg, 0], pos[sub_bg, 1],
        s=0.9, alpha=0.14, color="#94a3b8", edgecolors="none", rasterized=True,
    )

    # Points sondes répartis sur des cercles concentriques autour de J1
    probe_angles_deg = [-90, -45, 0, 45, 90]
    probe_radii = [0.20, 0.34]
    cell_radius = 0.018
    arrow_len = 0.058

    for ang_deg in probe_angles_deg:
        ang = np.radians(ang_deg)
        # Rayon guide issu de J1
        ax_field.plot(
            [j1_xy[0], j1_xy[0] + 0.43 * np.cos(ang)],
            [j1_xy[1], j1_xy[1] + 0.43 * np.sin(ang)],
            color="#cbd5e1", linestyle="--", linewidth=0.8, zorder=1,
        )
        for rad in probe_radii:
            cx = j1_xy[0] + rad * np.cos(ang)
            cy = j1_xy[1] + rad * np.sin(ang)
            mask_cell = (
                above
                & (angles["xh_norm"] > 0.35)
                & (np.hypot(pos[:, 0] - cx, pos[:, 1] - cy) <= cell_radius)
            )
            idx_cell = np.flatnonzero(mask_cell)
            if len(idx_cell) == 0:
                continue
            chosen = rng_plot.choice(idx_cell, size=min(10, len(idx_cell)), replace=False)
            vx = x_ee[chosen, 0] / angles["xh_norm"][chosen]
            vy = x_ee[chosen, 1] / angles["xh_norm"][chosen]
            is_fwd = np.abs(angles["delta_yaw_deg"][chosen]) <= 90.0

            for k in range(len(chosen)):
                col = "#2563eb" if is_fwd[k] else "#ea580c"
                ax_field.annotate(
                    "",
                    xy=(cx + arrow_len * vx[k], cy + arrow_len * vy[k]),
                    xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, alpha=0.72, mutation_scale=7.5),
                    zorder=4,
                )
            ax_field.scatter([cx], [cy], color="#0f172a", s=16, zorder=5)

    # Marqueur J1 et cible p* utilisée dans le panneau (c)
    ax_field.scatter([j1_xy[0]], [j1_xy[1]], color="#dc2626", marker="^", s=65, zorder=6, label="Axe $J_1$ (shoulder_pan)")
    ax_field.scatter([TARGET_P[0]], [TARGET_P[1]], facecolors="none", edgecolors="#16a34a", linewidths=1.8, s=95, zorder=6, label=r"Point sonde $\mathbf{p}^*$ (panneau c)")

    ax_field.set_xlim(-0.38, 0.52)
    ax_field.set_ylim(-0.46, 0.46)
    ax_field.set_aspect("equal", adjustable="box")
    ax_field.set_xlabel("X (m)")
    ax_field.set_ylabel("Y (m)")
    ax_field.set_title(r"(b) Projections radiales de $\hat{\mathbf{x}}_{\mathrm{ee}}$ dans $(X, Y)$", fontsize=10.2, pad=8)
    ax_field.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax_field.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # -------------------------------------------------------------------------
    # (c) Indépendance (pitch, roll) à position quasi fixée autour de p*
    # -------------------------------------------------------------------------
    dist_p = np.linalg.norm(pos - TARGET_P, axis=1)
    mask_ball = (dist_p <= BALL_RADIUS) & (angles["xh_norm"] > 0.25)
    n_ball = int(mask_ball.sum())

    sc_pr = ax_pr.scatter(
        angles["pitch_deg"][mask_ball],
        angles["roll_deg"][mask_ball],
        c=np.abs(angles["delta_yaw_mod_pi_deg"][mask_ball]),
        cmap="viridis",
        vmin=0.0,
        vmax=15.0,
        s=14.0,
        alpha=0.82,
        edgecolors="none",
        rasterized=True,
    )
    cbar = fig.colorbar(sc_pr, ax=ax_pr, shrink=0.88, pad=0.03)
    cbar.set_label(r"$|\Delta\psi|$ mod $180^\circ$ ($^\circ$)", fontsize=8.8)

    p_range = angles["pitch_deg"][mask_ball]
    r_range = angles["roll_deg"][mask_ball]
    y_med_str = f"{float(np.median(np.abs(angles['delta_yaw_mod_pi_deg'][mask_ball]))):.1f}".replace(".", "{,}")
    ax_pr.text(
        0.96, 0.04,
        (
            f"$\\|\\mathbf{{p}} - \\mathbf{{p}}^*\\|_2 \\leq {int(BALL_RADIUS * 1000)}$ mm ({n_ball} pts)\n"
            f"Tangage : $[{p_range.min():.0f}^\\circ,\\; {p_range.max():.0f}^\\circ]$\n"
            f"Roulis : $[{r_range.min():.0f}^\\circ,\\; {r_range.max():.0f}^\\circ]$\n"
            f"Médiane $|\\Delta\\psi|$ : ${y_med_str}^\\circ$"
        ),
        transform=ax_pr.transAxes,
        va="bottom", ha="right", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )

    ax_pr.set_xlim(-95, 95)
    ax_pr.set_ylim(-185, 185)
    ax_pr.set_xticks([-90, -45, 0, 45, 90])
    ax_pr.set_yticks([-180, -90, 0, 90, 180])
    ax_pr.set_xlabel(r"Tangage $\theta_{\mathrm{pitch}}$ ($^\circ$)")
    ax_pr.set_ylabel(r"Roulis $\phi_{\mathrm{roll}}$ ($^\circ$)")
    ax_pr.set_title(r"(c) Tangage et roulis libres à $\mathbf{p} \approx \mathbf{p}^*$ (2 DDL)", fontsize=10.2, pad=8)
    ax_pr.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    fig.suptitle(
        f"Analyse des 5 DDL contrôlés du SO-101 dans SE(3) ($N = {_fmt_int_fr(len(pos))}$, seed = {SEED})",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def print_dof_summary(pos: np.ndarray, angles: dict[str, np.ndarray]) -> None:
    """Affiche les statistiques reproductibles de l'analyse des 5 DDL."""
    valid = (angles["rho_j1"] > 0.08) & (angles["xh_norm"] > 0.25)
    dyaw = np.abs(angles["delta_yaw_mod_pi_deg"][valid])

    dist_p = np.linalg.norm(pos - TARGET_P, axis=1)
    mask_ball = (dist_p <= BALL_RADIUS) & (angles["xh_norm"] > 0.25)

    print(f"\n=== Statistiques 5 DDL SO-101 (N = {len(pos):,}, seed = {SEED}) ===")
    print(f"Tirages valides (rho_J1 > 80 mm, ||x_ee_xy|| > 0.25) : {valid.sum():,}")
    print(f"|delta_yaw| mod 180° : médiane = {np.median(dyaw):.2f}°, std = {np.std(angles['delta_yaw_mod_pi_deg'][valid]):.2f}°, P95 = {np.percentile(dyaw, 95):.2f}°")
    print(f"Voisinage p* = {TARGET_P.tolist()} (R = {BALL_RADIUS*1000:.0f} mm) : {mask_ball.sum()} configurations")
    print(f"  -> Tangage : [{angles['pitch_deg'][mask_ball].min():.1f}°, {angles['pitch_deg'][mask_ball].max():.1f}°]")
    print(f"  -> Roulis  : [{angles['roll_deg'][mask_ball].min():.1f}°, {angles['roll_deg'][mask_ball].max():.1f}°]")
    print(f"  -> |delta_yaw| mod 180° (médiane / P95) : {np.median(np.abs(angles['delta_yaw_mod_pi_deg'][mask_ball])):.2f}° / {np.percentile(np.abs(angles['delta_yaw_mod_pi_deg'][mask_ball]), 95):.2f}°")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    robot = SO101()
    dh, T0, Tee = init_fk(robot)
    j1_xy = get_j1_xy(robot)

    rng = np.random.default_rng(SEED)
    config = random_configuration(N_SAMPLES, robot.model.jnt_range, rng)
    pos, x_ee, y_ee = sample_poses(config, dh, T0, Tee)
    angles = compute_orientation_angles(pos, x_ee, y_ee, j1_xy)

    print_dof_summary(pos, angles)

    out_path = OUT_DIR / "fig6_analyse_5ddl.png"
    export_fig6_dof_analysis(pos, x_ee, angles, j1_xy, out_path)
    print(f"\nFigure générée :\n  - {out_path}")


if __name__ == "__main__":
    main()
