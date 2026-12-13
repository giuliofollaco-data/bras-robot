import mujoco
import numpy as np
from kinematics.forward_kinematics.fk import init_fk, forward
import pyvista as pv
import matplotlib.pyplot as plt

def random_configuration(N, joint_range, rng) :
    """Tire N configurations aléatoires à partir des limites angulaires de laisons pivot
        sortie : np.array(N, 5)"""

    config = np.empty((N, 5))
    for j, qrange in enumerate(joint_range[:-1,:]) :
        qmin, qmax = qrange[0], qrange[1]
        config[:, j] = rng.uniform(qmin, qmax, size=(N,))

    return config


def create_workspace(config, dh, T0, Tee) :
    """Renvoie la fk de N configurations angulaires aléatoires"""

    n = config.shape[0]
    workspace = np.empty((n, 3))
    for i in range(n) :

        # Forward
        T = forward(config[i], dh, T0, Tee)

        # p(x,y,z) et xee pour tester une contrainte d'orientation
        p = T[:3, 3]

        workspace[i, :] = p

    return workspace


def add_robot_mesh(plotter, robot) :
    """Ajoute les maillages visuels du SO-101 à q = 0 dans un Plotter PyVista."""
    model = robot.model
    data = mujoco.MjData(model)  # type: ignore
    mujoco.mj_resetData(model, data)  # type: ignore
    mujoco.mj_forward(model, data)  # type: ignore

    for g in range(model.ngeom) :
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[g] != 2 :
            continue

        m_id = model.geom_dataid[g]
        v_adr, v_num = model.mesh_vertadr[m_id], model.mesh_vertnum[m_id]
        f_adr, f_num = model.mesh_faceadr[m_id], model.mesh_facenum[m_id]

        verts_local = model.mesh_vert[v_adr : v_adr + v_num]
        faces_raw = model.mesh_face[f_adr : f_adr + f_num]

        R = data.geom_xmat[g].reshape(3, 3)
        p = data.geom_xpos[g]
        verts_world = verts_local @ R.T + p

        faces = np.hstack([np.full((f_num, 1), 3, dtype=np.int64), faces_raw])
        mesh = pv.PolyData(verts_world, faces)

        mat_id = model.geom_matid[g]
        rgba = model.mat_rgba[mat_id] if mat_id >= 0 else model.geom_rgba[g]
        plotter.add_mesh(mesh, color=rgba[:3].tolist(), opacity=float(rgba[3]), smooth_shading=True)


def scatter_workspace(workspace, robot=None) :
    """Trace le workspace en 3D sur GPU via PyVista (OpenGL)"""
    cloud = pv.PolyData(workspace)
    rayon = np.linalg.norm(workspace, axis=1)

    plotter = pv.Plotter()
    plotter.add_points(
        cloud,
        scalars=rayon,
        cmap="turbo",
        point_size=3.0,
        opacity=0.35 if robot is not None else 0.8,
        render_points_as_spheres=False,
        scalar_bar_args={"title": "r (m)"},
    )
    if robot is not None :
        add_robot_mesh(plotter, robot)
    plotter.add_axes()
    plotter.show_bounds(
        grid="back",
        location="outer",
        xtitle="x0",
        ytitle="y0",
        ztitle="z0",
    )
    plotter.add_title("Reachable workspace")
    plotter.show()

def repere_orthonorme(r):
    # 1. Normaliser l'axe r
    r = np.asarray(r, dtype=float)
    r = r / np.linalg.norm(r)
    
    # 2. Choisir un vecteur auxiliaire non colinéaire à r
    # On prend l'axe canonique (X ou Y) ayant la plus petite projection sur r
    aux = np.array([1.0, 0.0, 0.0]) if abs(r[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    
    # 3. Calculer u orthogonal à r (et normalisé)
    u = np.cross(aux, r)
    u = u / np.linalg.norm(u)
    
    # 4. Calculer v pour compléter la base directe (u ^ v = r)
    v = np.cross(r, u)
    
    return u, v

def _format_axis_label(vec, fallback):
    """Retourne un label lisible si vec est aligné sur un axe canonique, sinon ses composantes."""
    for name, axis in (("X", [1, 0, 0]), ("Y", [0, 1, 0]), ("Z", [0, 0, 1])):
        if np.allclose(vec, axis):
            return f"{name} (m)"
        if np.allclose(vec, -np.array(axis)):
            return f"-{name} (m)"
    return f"{fallback} = ({vec[0]:.2f}, {vec[1]:.2f}, {vec[2]:.2f}) (m)"


def scatter_plan_coupe(workspace, axis, eps=None, offset=0.0):
    """Trace la projection (ou coupe d'épaisseur 2*eps) du workspace sur le plan orthogonal à axis."""
    r = np.asarray(axis, dtype=float)
    r = r / np.linalg.norm(r)
    u, v = repere_orthonorme(r)

    depth = workspace @ r
    if eps is not None:
        mask = np.abs(depth - offset) <= eps
        pts = workspace[mask]
        c_vals = np.linalg.norm(pts, axis=1)
        c_label = "Rayon à la base (m)"
        mode_str = f"Coupe |w·n - {offset:.2f}| ≤ {eps:.3f} m"
    else:
        pts = workspace
        c_vals = depth
        c_label = "Profondeur selon n (m)"
        mode_str = "Projection orthogonale"

    x = pts @ u
    y = pts @ v

    fig, ax = plt.subplots(figsize=(8, 7), dpi=130)
    sc = ax.scatter(
        x,
        y,
        c=c_vals,
        cmap="turbo",
        s=1.5 if eps is None else 4.0,
        alpha=0.25 if eps is None else 0.7,
        edgecolors="none",
        rasterized=True,
    )
    fig.colorbar(sc, ax=ax, label=c_label, shrink=0.85)

    ax.scatter([0.0], [0.0], color="black", marker="+", s=90, linewidths=1.5, zorder=5, label="Base")
    ax.axhline(0.0, color="gray", linewidth=0.6, alpha=0.5)
    ax.axvline(0.0, color="gray", linewidth=0.6, alpha=0.5)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(_format_axis_label(u, "u"))
    ax.set_ylabel(_format_axis_label(v, "v"))
    ax.set_title(
        f"{mode_str} — n = ({r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f}) ({len(pts):,} pts)"
    )
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__" :
    from so101_sim.robot import SO101

    # Initialisation
    robot = SO101()
    joint_range = robot.model.jnt_range
    rng = np.random.default_rng(42)
    dh, T0, Tee = init_fk(robot)
    N = 100_000

    # Visualisation PyVista (GPU / OpenGL)
    config = random_configuration(N, joint_range, rng)
    workspace = create_workspace(config, dh, T0, Tee)
    axis = np.array([0, 1, 0])
    scatter_plan_coupe(workspace, axis)