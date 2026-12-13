"""Export haute résolution (300 DPI) de l'analyse du dexterous workspace du SO-101.

Met en évidence la distinction entre :
  - le reachable workspace W (toute orientation),
  - le dexterous workspace strict dans SO(3) (vide pour un 5 DDL),
  - la dextérité locale en tangage Delta_theta(rho, z) dans le plan sagittal,
  - et les sous-espaces fonctionnels sur le plan de travail (z >= 0) pour des
    orientations de préhension typiques (prise verticale par le dessus vs horizontale).

Génère :
  - `kinematics/forward_kinematics/figures/fig7_dexterous_workspace.png`

Exécution depuis la racine du dépôt :
    uv run python -m kinematics.forward_kinematics.export_dexterous_workspace_figure
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from kinematics.forward_kinematics.fk import forward, init_fk
from kinematics.forward_kinematics.workspace import random_configuration
from so101_sim.robot import SO101


SEED = 42
N_SAMPLES = 250_000
CELL_SIZE = 0.014  # grille 14 mm x 14 mm en (rho, z)
MIN_CELL_PTS = 5
OUT_DIR = Path(__file__).resolve().parent / "figures"


def _fmt_int_fr(n: int) -> str:
    """Formate un entier avec espace fine française (ex. 250 000)."""
    return f"{n:,}".replace(",", "\u202f")


def get_j1_xy_and_skeleton(robot: SO101) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (x1, y1) de J1 et le squelette du SO-101 à q = 0 (en coordonnées monde)."""
    model = robot.model
    data = mujoco.MjData(model)  # type: ignore
    mujoco.mj_resetData(model, data)  # type: ignore
    mujoco.mj_forward(model, data)  # type: ignore

    j1_xy = data.xanchor[model.joint("shoulder_pan").id, :2].copy()
    pts = [data.site_xpos[model.site("baseframe").id].copy()]
    for name in robot.joint_names:
        pts.append(data.xanchor[model.joint(name).id].copy())
    pts.append(data.site_xpos[model.site("gripperframe").id].copy())
    return j1_xy, np.asarray(pts)


def sample_positions_and_approach(
    config: np.ndarray,
    dh,
    T0,
    Tee,
) -> tuple[np.ndarray, np.ndarray]:
    """Évalue la FK sur N configurations et retourne (pos, x_ee) de forme (N, 3)."""
    n = config.shape[0]
    pos = np.empty((n, 3))
    x_ee = np.empty((n, 3))
    for i in range(n):
        T = forward(config[i], dh, T0, Tee)
        pos[i] = T[:3, 3]
        x_ee[i] = T[:3, 0]
    return pos, x_ee


def circular_span_deg(angles_rad: np.ndarray) -> float:
    """Étendue angulaire exacte sur le cercle S^1 (en degrés, dans [0, 360])."""
    if len(angles_rad) < 2:
        return 0.0
    a = np.sort(angles_rad)
    gaps = np.diff(a)
    wrap_gap = (2.0 * np.pi) - (a[-1] - a[0])
    max_gap = max(float(gaps.max()), float(wrap_gap))
    return float(np.degrees(2.0 * np.pi - max_gap))


def compute_sagittal_dexterity_grid(
    rho: np.ndarray,
    z: np.ndarray,
    theta_sag: np.ndarray,
    cell_size: float = CELL_SIZE,
    min_pts: int = MIN_CELL_PTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcule la carte de chaleur Delta_theta_sag(rho, z) et le comptage par cellule."""
    rho_edges = np.arange(0.0, float(rho.max()) + cell_size, cell_size)
    z_edges = np.arange(float(z.min()) - cell_size, float(z.max()) + cell_size, cell_size)

    nr = len(rho_edges) - 1
    nz = len(z_edges) - 1

    ir = np.clip(np.searchsorted(rho_edges, rho, side="right") - 1, 0, nr - 1)
    iz = np.clip(np.searchsorted(z_edges, z, side="right") - 1, 0, nz - 1)

    flat_idx = iz * nr + ir
    order = np.argsort(flat_idx)
    flat_sorted = flat_idx[order]
    theta_sorted = theta_sag[order]

    unique_cells, start_idx, counts = np.unique(flat_sorted, return_index=True, return_counts=True)

    span_grid = np.full((nz, nr), np.nan, dtype=float)
    count_grid = np.zeros((nz, nr), dtype=int)

    for cell, s, c in zip(unique_cells, start_idx, counts):
        zi = cell // nr
        ri = cell % nr
        count_grid[zi, ri] = c
        if c >= min_pts:
            span_grid[zi, ri] = circular_span_deg(theta_sorted[s : s + c])

    return rho_edges, z_edges, span_grid, count_grid


def export_fig7_dexterous_workspace(
    pos: np.ndarray,
    rho: np.ndarray,
    theta_sag: np.ndarray,
    rho_edges: np.ndarray,
    z_edges: np.ndarray,
    span_grid: np.ndarray,
    j1_xy: np.ndarray,
    skeleton_q0: np.ndarray,
    out_path: Path,
) -> None:
    """Génère la planche 1x2 (300 DPI) : carte de dextérité sagittale + emprises fonctionnelles."""
    fig, (ax_sag, ax_xy) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300)

    # -------------------------------------------------------------------------
    # (a) Carte de chaleur Delta_theta_sag(rho, z) dans le plan sagittal
    # -------------------------------------------------------------------------
    mesh = ax_sag.pcolormesh(
        rho_edges,
        z_edges,
        span_grid,
        cmap="turbo",
        vmin=0.0,
        vmax=200.0,
        shading="flat",
        rasterized=True,
    )
    cbar = fig.colorbar(mesh, ax=ax_sag, shrink=0.90, pad=0.03)
    cbar.set_label(r"Amplitude de tangage $\Delta\theta_{\mathrm{sag}}(\rho, z)$ ($^\circ$)", fontsize=9.2)

    # Plan de table z = 0 et squelette q = 0 dans (rho, z)
    ax_sag.axhspan(z_edges[0], 0.0, color="#64748b", alpha=0.18, zorder=2)
    ax_sag.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.3, zorder=5, label="Plan de table ($z = 0$)")

    skel_rho = np.hypot(skeleton_q0[:, 0] - j1_xy[0], skeleton_q0[:, 1] - j1_xy[1])
    # Base -> J1 -> ... -> EE : on trace à partir de J1 (indice 1) pour ancrer à rho = 0
    ax_sag.plot(
        skel_rho[1:],
        skeleton_q0[1:, 2],
        color="#111827",
        linewidth=2.0,
        marker="o",
        markersize=3.8,
        zorder=6,
        label=r"SO-101 ($\mathbf{q}=\mathbf{0}$)",
    )

    ax_sag.set_xlim(0.0, 0.48)
    ax_sag.set_ylim(-0.24, 0.55)
    ax_sag.set_aspect("equal", adjustable="box")
    ax_sag.set_xlabel(r"Portée radiale depuis $J_1$, $\rho$ (m)")
    ax_sag.set_ylabel(r"Altitude $Z$ (m)")
    ax_sag.set_title(r"(a) Dextérité en tangage $\Delta\theta_{\mathrm{sag}}(\rho, z)$ (plan sagittal)", fontsize=10.5, pad=8)
    ax_sag.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax_sag.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    # -------------------------------------------------------------------------
    # (b) Reachable vs zones fonctionnelles au-dessus de la table (z >= 0)
    # -------------------------------------------------------------------------
    above = pos[:, 2] >= 0.0
    theta_deg = np.degrees(theta_sag)

    # Prise horizontale (|theta_sag| <= 15°) et prise verticale par le dessus (|theta_sag + 90°| <= 15°)
    mask_horiz = above & (np.abs(theta_deg) <= 15.0)
    mask_topdown = above & (np.abs(theta_deg + 90.0) <= 15.0)

    rng_plot = np.random.default_rng(SEED)
    sub_reach = rng_plot.choice(np.flatnonzero(above), size=min(35_000, int(above.sum())), replace=False)
    sub_horiz = rng_plot.choice(np.flatnonzero(mask_horiz), size=min(15_000, int(mask_horiz.sum())), replace=False)
    sub_top = rng_plot.choice(np.flatnonzero(mask_topdown), size=min(15_000, int(mask_topdown.sum())), replace=False)

    ax_xy.scatter(
        pos[sub_reach, 0], pos[sub_reach, 1],
        s=1.2, alpha=0.22, color="#94a3b8", edgecolors="none", rasterized=True,
    )
    ax_xy.scatter(
        pos[sub_horiz, 0], pos[sub_horiz, 1],
        s=1.8, alpha=0.45, color="#2563eb", edgecolors="none", rasterized=True,
    )
    ax_xy.scatter(
        pos[sub_top, 0], pos[sub_top, 1],
        s=2.2, alpha=0.62, color="#ea580c", edgecolors="none", rasterized=True,
    )

    ax_xy.scatter([j1_xy[0]], [j1_xy[1]], color="#111827", marker="^", s=65, zorder=6)
    ax_xy.axhline(0.0, color="gray", linewidth=0.6, alpha=0.4)
    ax_xy.axvline(0.0, color="gray", linewidth=0.6, alpha=0.4)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#94a3b8", markersize=5.5, alpha=0.7, label=r"Reachable $\mathcal{W}_{z \geq 0}$ (toute orientation)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#2563eb", markersize=5.5, alpha=0.85, label=r"Prise horizontale ($|\theta_{\mathrm{sag}}| \leq 15^\circ$)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#ea580c", markersize=5.5, alpha=0.90, label=r"Prise verticale dessus ($|\theta_{\mathrm{sag}} + 90^\circ| \leq 15^\circ$)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#111827", markersize=7.0, label="Axe $J_1$ (shoulder_pan)"),
    ]

    ax_xy.set_xlim(-0.38, 0.52)
    ax_xy.set_ylim(-0.46, 0.46)
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_title(r"(b) Emprises fonctionnelles au-dessus de la table ($Z \geq 0$)", fontsize=10.5, pad=8)
    ax_xy.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax_xy.legend(handles=legend_handles, loc="lower left", fontsize=7.8, frameon=True, framealpha=0.94)

    fig.suptitle(
        f"Dextérité en orientation et sous-espaces fonctionnels du SO-101 ($N = {_fmt_int_fr(len(pos))}$, seed = {SEED})",
        fontsize=12.5,
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def print_dexterity_summary(
    pos: np.ndarray,
    rho: np.ndarray,
    theta_sag: np.ndarray,
    z_edges: np.ndarray,
    span_grid: np.ndarray,
) -> None:
    """Affiche les statistiques reproductibles de dextérité pour le rapport."""
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    above_rows = z_centers >= 0.0

    valid_all = ~np.isnan(span_grid)
    valid_above = valid_all & above_rows[:, None]

    vals_above = span_grid[valid_above]
    pct_90 = 100.0 * np.mean(vals_above >= 90.0)
    pct_180 = 100.0 * np.mean(vals_above >= 180.0)

    above = pos[:, 2] >= 0.0
    theta_deg = np.degrees(theta_sag)
    mask_horiz = above & (np.abs(theta_deg) <= 15.0)
    mask_topdown = above & (np.abs(theta_deg + 90.0) <= 15.0)

    print(f"\n=== Statistiques de dextérité en tangage SO-101 (N = {len(pos):,}, seed = {SEED}) ===")
    print(f"Cellules valides en (rho, z >= 0) (pas {CELL_SIZE*1000:.0f} mm) : {valid_above.sum()}")
    print(f"Delta_theta_sag max (z >= 0)     : {np.nanmax(vals_above):.1f}°")
    print(f"Delta_theta_sag médiane (z >= 0) : {np.nanmedian(vals_above):.1f}°")
    print(f"Surface sagittale (z >= 0) avec Delta_theta >= 90°  : {pct_90:.1f} %")
    print(f"Surface sagittale (z >= 0) avec Delta_theta >= 180° : {pct_180:.1f} %")
    print(f"Prise horizontale (|theta| <= 15°, z >= 0) : {mask_horiz.sum():,} pts ({100.0 * mask_horiz.sum() / above.sum():.1f} % de W_z>=0), rho in [{rho[mask_horiz].min():.3f}, {rho[mask_horiz].max():.3f}] m")
    print(f"Prise verticale dessus (|theta + 90°| <= 15°, z >= 0) : {mask_topdown.sum():,} pts ({100.0 * mask_topdown.sum() / above.sum():.1f} % de W_z>=0), rho in [{rho[mask_topdown].min():.3f}, {rho[mask_topdown].max():.3f}] m")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    robot = SO101()
    dh, T0, Tee = init_fk(robot)
    j1_xy, skeleton_q0 = get_j1_xy_and_skeleton(robot)

    rng = np.random.default_rng(SEED)
    config = random_configuration(N_SAMPLES, robot.model.jnt_range, rng)
    pos, x_ee = sample_positions_and_approach(config, dh, T0, Tee)

    # Coordonnée radiale depuis J1 et angle de tangage signé dans le plan sagittal (-pi, pi]
    dx = pos[:, 0] - j1_xy[0]
    dy = pos[:, 1] - j1_xy[1]
    rho = np.hypot(dx, dy)
    safe_rho = np.where(rho > 1e-8, rho, 1.0)
    x_rad = (x_ee[:, 0] * dx + x_ee[:, 1] * dy) / safe_rho
    theta_sag = np.arctan2(x_ee[:, 2], x_rad)

    rho_edges, z_edges, span_grid, _ = compute_sagittal_dexterity_grid(rho, pos[:, 2], theta_sag)
    print_dexterity_summary(pos, rho, theta_sag, z_edges, span_grid)

    out_path = OUT_DIR / "fig7_dexterous_workspace.png"
    export_fig7_dexterous_workspace(
        pos, rho, theta_sag, rho_edges, z_edges, span_grid, j1_xy, skeleton_q0, out_path
    )
    print(f"\nFigure générée :\n  - {out_path}")


if __name__ == "__main__":
    main()
