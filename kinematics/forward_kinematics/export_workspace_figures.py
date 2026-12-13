"""Export haute résolution (300 DPI) des figures de l'espace de travail (Jalon 1.4).

Utilise directement les fonctions de `fk.py` et `workspace.py` (seed = 42, N = 100 000)
et génère deux figures prêtes pour le rapport LaTeX dans `kinematics/forward_kinematics/figures/` :
  - `fig4_workspace_3d.png`       : vue 3D GPU (PyVista) + maillage SO-101 (q = 0) + plan de table z = 0
  - `fig5_workspace_coupes_2d.png`: planche 2x2 de coupes et projection 2D (300 DPI)

Exécution depuis la racine du dépôt :
    uv run python -m kinematics.forward_kinematics.export_workspace_figures
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pyvista as pv

from kinematics.forward_kinematics.fk import init_fk
from kinematics.forward_kinematics.workspace import (
    add_robot_mesh,
    create_workspace,
    random_configuration,
)
from so101_sim.robot import SO101


SEED = 42
N_SAMPLES = 100_000
SLICE_EPS = 0.01  # demi-épaisseur de coupe : ±10 mm
OUT_DIR = Path(__file__).resolve().parent / "figures"


def get_robot_skeleton_q0(robot: SO101) -> np.ndarray:
    """Retourne les points (base -> joints -> gripperframe) du SO-101 à q = 0 pour surimpression 2D."""
    model = robot.model
    data = mujoco.MjData(model)  # type: ignore
    mujoco.mj_resetData(model, data)  # type: ignore
    mujoco.mj_forward(model, data)  # type: ignore

    pts = [data.site_xpos[model.site("baseframe").id].copy()]
    for name in robot.joint_names:
        pts.append(data.xanchor[model.joint(name).id].copy())
    pts.append(data.site_xpos[model.site("gripperframe").id].copy())
    return np.asarray(pts)


def export_fig4_workspace_3d(workspace: np.ndarray, robot: SO101, out_path: Path) -> None:
    """Figure 4 : Vue 3D GPU (PyVista) du workspace + SO-101 à q = 0 + plan de table z = 0."""
    pv.OFF_SCREEN = True

    cloud = pv.PolyData(workspace)
    rayon = np.linalg.norm(workspace, axis=1)

    plotter = pv.Plotter(off_screen=True, window_size=(2100, 1500))
    plotter.set_background("white")

    # Plan de table z = 0 (découpé autour du workspace pour préserver le cadrage)
    table_plane = pv.Plane(
        center=(0.08, 0.0, 0.0),
        direction=(0.0, 0.0, 1.0),
        i_size=0.98,
        j_size=0.98,
        i_resolution=1,
        j_resolution=1,
    )
    plotter.add_mesh(
        table_plane,
        color="#cbd5e1",
        opacity=0.28,
        show_edges=True,
        edge_color="#64748b",
        line_width=1.5,
    )

    # Nuage de points du workspace atteignable
    plotter.add_points(
        cloud,
        scalars=rayon,
        cmap="turbo",
        point_size=3.5,
        opacity=0.32,
        render_points_as_spheres=False,
        scalar_bar_args={
            "title": "Rayon r (m)\n",
            "color": "black",
            "title_font_size": 26,
            "label_font_size": 22,
            "vertical": True,
            "position_x": 0.87,
            "position_y": 0.18,
            "height": 0.64,
            "width": 0.042,
            "fmt": "%.2f",
        },
    )

    # Maillage 3D réel du SO-101 à q = 0
    add_robot_mesh(plotter, robot)

    plotter.show_bounds(
        grid="back",
        location="outer",
        color="black",
        xtitle="X (m)",
        ytitle="Y (m)",
        ztitle="Z (m)",
        font_size=13,
        n_xlabels=5,
        n_ylabels=5,
        n_zlabels=5,
        padding=0.02,
    )

    # Caméra 3/4 reculée pour cadrer l'intégralité du dôme, des axes gradués et du bras
    plotter.camera_position = [
        (1.52, -1.48, 0.98),  # position caméra
        (0.08, 0.00, 0.13),   # point visé (légèrement décalé pour équilibrer la barre de couleur à droite)
        (0.00, 0.00, 1.00),   # vecteur vertical
    ]

    plotter.screenshot(str(out_path))
    plotter.close()


def _fmt_int_fr(n: int) -> str:
    """Formate un entier avec espace fine française (ex. 100 000)."""
    return f"{n:,}".replace(",", "\u202f")


def export_fig5_coupes_2d(workspace: np.ndarray, skeleton_q0: np.ndarray, out_path: Path) -> None:
    """Figure 5 : Planche 2x2 (300 DPI) de coupes orthogonales et projection utile (z >= 0)."""
    rayon = np.linalg.norm(workspace, axis=1)
    r_min, r_max = float(rayon.min()), float(rayon.max())

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.6, 10.6),
        dpi=300,
        gridspec_kw={"height_ratios": [0.86, 1.0], "hspace": 0.28, "wspace": 0.24},
    )
    (ax_xz, ax_yz), (ax_xy_slice, ax_xy_proj) = axes

    lim_x = (-0.48, 0.54)
    lim_y = (-0.50, 0.50)
    lim_z = (-0.26, 0.58)

    # --- (a) Coupe sagittale (X, Z) à |Y| <= eps ---
    mask_y = np.abs(workspace[:, 1]) <= SLICE_EPS
    pts_y = workspace[mask_y]
    sc_r = ax_xz.scatter(
        pts_y[:, 0], pts_y[:, 2],
        c=rayon[mask_y], cmap="turbo", vmin=r_min, vmax=r_max,
        s=3.2, alpha=0.70, edgecolors="none", rasterized=True,
    )
    ax_xz.axhspan(lim_z[0], 0.0, color="#94a3b8", alpha=0.14, zorder=0)
    ax_xz.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Plan de table ($z = 0$)")
    ax_xz.plot(
        skeleton_q0[:, 0], skeleton_q0[:, 2],
        color="#111827", linewidth=2.0, marker="o", markersize=3.8,
        zorder=5, label=r"SO-101 ($\mathbf{q}=\mathbf{0}$)",
    )
    ax_xz.scatter([0.0], [0.0], color="#111827", marker="^", s=55, zorder=6)
    ax_xz.set_xlim(*lim_x)
    ax_xz.set_ylim(*lim_z)
    ax_xz.set_aspect("equal", adjustable="box")
    ax_xz.set_xlabel("X (m)")
    ax_xz.set_ylabel("Z (m)")
    ax_xz.set_title(
        f"(a) Coupe sagittale $(X, Z)$ — $|Y| \\leq 10$ mm ({_fmt_int_fr(len(pts_y))} pts)",
        fontsize=10.5,
        pad=8,
    )
    ax_xz.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax_xz.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    # --- (b) Coupe frontale (Y, Z) à |X| <= eps ---
    mask_x = np.abs(workspace[:, 0]) <= SLICE_EPS
    pts_x = workspace[mask_x]
    ax_yz.scatter(
        pts_x[:, 1], pts_x[:, 2],
        c=rayon[mask_x], cmap="turbo", vmin=r_min, vmax=r_max,
        s=3.2, alpha=0.70, edgecolors="none", rasterized=True,
    )
    ax_yz.axhspan(lim_z[0], 0.0, color="#94a3b8", alpha=0.14, zorder=0)
    ax_yz.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Plan de table ($z = 0$)")
    ax_yz.scatter([0.0], [0.0], color="#111827", marker="^", s=55, zorder=6, label="Origine base")
    ax_yz.set_xlim(*lim_y)
    ax_yz.set_ylim(*lim_z)
    ax_yz.set_aspect("equal", adjustable="box")
    ax_yz.set_xlabel("Y (m)")
    ax_yz.set_ylabel("Z (m)")
    ax_yz.set_title(
        f"(b) Coupe frontale $(Y, Z)$ — $|X| \\leq 10$ mm ({_fmt_int_fr(len(pts_x))} pts)",
        fontsize=10.5,
        pad=8,
    )
    ax_yz.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax_yz.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.92)

    # --- (c) Coupe horizontale (X, Y) au plan d'épaule Z = 0.12 ± 0.01 m ---
    z_sh = 0.12
    mask_z = np.abs(workspace[:, 2] - z_sh) <= SLICE_EPS
    pts_z = workspace[mask_z]
    ax_xy_slice.scatter(
        pts_z[:, 0], pts_z[:, 1],
        c=rayon[mask_z], cmap="turbo", vmin=r_min, vmax=r_max,
        s=4.5, alpha=0.78, edgecolors="none", rasterized=True,
    )
    ax_xy_slice.scatter([0.0], [0.0], color="#111827", marker="+", s=85, linewidths=1.5, zorder=6, label="Origine base")
    ax_xy_slice.axhline(0.0, color="gray", linewidth=0.6, alpha=0.4)
    ax_xy_slice.axvline(0.0, color="gray", linewidth=0.6, alpha=0.4)
    ax_xy_slice.set_xlim(*lim_x)
    ax_xy_slice.set_ylim(*lim_y)
    ax_xy_slice.set_aspect("equal", adjustable="box")
    ax_xy_slice.set_xlabel("X (m)")
    ax_xy_slice.set_ylabel("Y (m)")
    ax_xy_slice.set_title(
        f"(c) Coupe horizontale $(X, Y)$ — $Z = 0{{,}}12 \\pm 0{{,}}01$ m ({_fmt_int_fr(len(pts_z))} pts)",
        fontsize=10.5,
        pad=8,
    )
    ax_xy_slice.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax_xy_slice.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    # --- (d) Projection horizontale (X, Y) de l'espace utile au-dessus de la table (z >= 0) ---
    mask_above = workspace[:, 2] >= 0.0
    pts_above = workspace[mask_above]
    order = np.argsort(pts_above[:, 2])
    pts_sorted = pts_above[order]
    sc_z = ax_xy_proj.scatter(
        pts_sorted[:, 0], pts_sorted[:, 1],
        c=pts_sorted[:, 2], cmap="viridis", vmin=0.0, vmax=float(workspace[:, 2].max()),
        s=1.2, alpha=0.40, edgecolors="none", rasterized=True,
    )
    ax_xy_proj.scatter([0.0], [0.0], color="#111827", marker="+", s=85, linewidths=1.5, zorder=6, label="Origine base")
    ax_xy_proj.axhline(0.0, color="gray", linewidth=0.6, alpha=0.4)
    ax_xy_proj.axvline(0.0, color="gray", linewidth=0.6, alpha=0.4)
    ax_xy_proj.set_xlim(*lim_x)
    ax_xy_proj.set_ylim(*lim_y)
    ax_xy_proj.set_aspect("equal", adjustable="box")
    ax_xy_proj.set_xlabel("X (m)")
    ax_xy_proj.set_ylabel("Y (m)")
    pct_above = f"{100.0 * mask_above.mean():.1f}".replace(".", ",")
    ax_xy_proj.set_title(
        f"(d) Emprise utile $(X, Y)$ pour $Z \\geq 0$ ({pct_above} % des tirages)",
        fontsize=10.5,
        pad=8,
    )
    ax_xy_proj.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax_xy_proj.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    # Deux barres de couleur horizontales sous la ligne du bas (sans chevauchement)
    fig.subplots_adjust(top=0.92, bottom=0.12, left=0.07, right=0.97)
    pos_c = ax_xy_slice.get_position()
    pos_d = ax_xy_proj.get_position()
    cbar_h = 0.020
    cbar_y = 0.042

    cax_r = fig.add_axes([pos_c.x0, cbar_y, pos_c.width, cbar_h])
    cbar_r = fig.colorbar(sc_r, cax=cax_r, orientation="horizontal")
    cbar_r.solids.set(alpha=1.0)
    cbar_r.set_label("Rayon à la base $r$ (m) — panneaux (a)–(c)", fontsize=9.5)

    cax_z = fig.add_axes([pos_d.x0, cbar_y, pos_d.width, cbar_h])
    cbar_z = fig.colorbar(sc_z, cax=cax_z, orientation="horizontal")
    cbar_z.solids.set(alpha=1.0)
    cbar_z.set_label("Altitude $Z$ (m) — panneau (d)", fontsize=9.5)

    fig.suptitle(
        f"Coupes orthogonales et emprise utile de l'espace de travail SO-101 ($N = {_fmt_int_fr(len(workspace))}$, seed = {SEED})",
        fontsize=12.5,
        y=0.968,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def print_workspace_summary(workspace: np.ndarray) -> None:
    """Affiche les statistiques reproductibles du workspace pour le rapport."""
    r3d = np.linalg.norm(workspace, axis=1)
    rxy = np.linalg.norm(workspace[:, :2], axis=1)
    above = workspace[:, 2] >= 0.0
    r3d_above = r3d[above]
    rxy_above = rxy[above]

    print(f"\n=== Statistiques du workspace SO-101 (N = {len(workspace):,}, seed = {SEED}) ===")
    print(f"X : [{workspace[:, 0].min():+.4f}, {workspace[:, 0].max():+.4f}] m")
    print(f"Y : [{workspace[:, 1].min():+.4f}, {workspace[:, 1].max():+.4f}] m")
    print(f"Z : [{workspace[:, 2].min():+.4f}, {workspace[:, 2].max():+.4f}] m")
    print(f"Rayon 3D ||p||      : [{r3d.min():.4f}, {r3d.max():.4f}] m")
    print(f"Rayon horizontal xy : [{rxy.min():.4f}, {rxy.max():.4f}] m")
    print(f"Configurations au-dessus de la table (z >= 0) : {above.sum():,} / {len(workspace):,} ({100.0 * above.mean():.2f} %)")
    print(f"  -> X (z >= 0) : [{workspace[above, 0].min():+.4f}, {workspace[above, 0].max():+.4f}] m")
    print(f"  -> Y (z >= 0) : [{workspace[above, 1].min():+.4f}, {workspace[above, 1].max():+.4f}] m")
    print(f"  -> Rayon 3D (z >= 0) : [{r3d_above.min():.4f}, {r3d_above.max():.4f}] m")
    print(f"  -> Rayon xy (z >= 0) : [{rxy_above.min():.4f}, {rxy_above.max():.4f}] m")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    robot = SO101()
    joint_range = robot.model.jnt_range
    rng = np.random.default_rng(SEED)
    dh, T0, Tee = init_fk(robot)

    config = random_configuration(N_SAMPLES, joint_range, rng)
    workspace = create_workspace(config, dh, T0, Tee)
    skeleton_q0 = get_robot_skeleton_q0(robot)

    print_workspace_summary(workspace)

    f4 = OUT_DIR / "fig4_workspace_3d.png"
    f5 = OUT_DIR / "fig5_workspace_coupes_2d.png"

    export_fig4_workspace_3d(workspace, robot, f4)
    export_fig5_coupes_2d(workspace, skeleton_q0, f5)

    print("\nFigures générées :")
    for p in (f4, f5):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
