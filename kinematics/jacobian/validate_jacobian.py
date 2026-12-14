"""Validation croisée triple et visualisation de la Jacobienne géométrique (jalon P2.2).

Ce script compare l'implémentation `jacobian_geometric` à deux références indépendantes :
  1. L'oracle MuJoCo (`mujoco.mj_jacSite` sur `gripperframe`),
  2. Les différences finies centrées (`jac_difference_finie` sur `fk.forward`),
sur N = 1 000 configurations aléatoires, 4 cas limites déterministes et une trajectoire
articulaire lisse, puis exporte 3 figures 300 DPI dans `kinematics/jacobian/figures/`.

Exécution depuis la racine du dépôt :
    uv run python kinematics/jacobian/validate_jacobian.py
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

from kinematics.forward_kinematics.fk import init_fk
from kinematics.jacobian.jacobian_geometric import (
    jac_difference_finie,
    jacobian_geometric,
)
from so101_sim.robot import SO101


SEED = 42
N_SAMPLES = 1_000
N_TRAJ = 250
H_DEFAULT = 1e-5
THRESH_MJ = 1e-12   # critère jalon 2.2 : analytique vs mj_jacSite
THRESH_FD = 1e-6    # critère jalon 2.2 : analytique vs différences finies
LOG_FLOOR = 1e-17   # plancher d'affichage en log10

OUT_DIR = Path(__file__).resolve().parent / "figures"


def eval_mujoco_jac(robot: SO101, data, jacp: np.ndarray, jacr: np.ndarray, site_id: int, q: np.ndarray) -> np.ndarray:
    """Évalue la Jacobienne géométrique 6x5 de référence via `mujoco.mj_jacSite`."""
    data.qpos[robot._arm_qpos] = q
    mujoco.mj_forward(robot.model, data)
    mujoco.mj_jacSite(robot.model, data, jacp, jacr, site_id)
    return np.vstack((jacp[:, robot._arm_qvel], jacr[:, robot._arm_qvel]))


def print_report(
    err_mj_v: np.ndarray,
    err_mj_w: np.ndarray,
    err_fd_v: np.ndarray,
    err_fd_w: np.ndarray,
    err_fd_mj: np.ndarray,
    edge_results: list[tuple[str, float, float]],
    timings_us: tuple[float, float, float],
):
    """Affiche les tableaux récapitulatifs (format Markdown) dans le terminal."""
    err_mj = np.maximum(err_mj_v, err_mj_w)
    err_fd = np.maximum(err_fd_v, err_fd_w)

    print(f"\n=== 1. Validation croisée triple (N = {len(err_mj):,}, seed = {SEED}, h = {H_DEFAULT:.0e}) ===\n")
    print("| Comparaison | Médiane | Percentile 99 | Maximum | Seuil | Statut |")
    print("|---|---:|---:|---:|---:|:---:|")
    rows = [
        ("$\\|J_{v,\\text{geom}} - J_{v,\\text{mj}}\\|_\\infty$ (m/rad)", err_mj_v, THRESH_MJ),
        ("$\\|J_{\\omega,\\text{geom}} - J_{\\omega,\\text{mj}}\\|_\\infty$ (1)", err_mj_w, THRESH_MJ),
        ("$\\|J_{\\text{geom}} - J_{\\text{mj}}\\|_\\infty$ (global)", err_mj, THRESH_MJ),
        ("$\\|J_{v,\\text{geom}} - J_{v,\\text{DF}}\\|_\\infty$ (m/rad)", err_fd_v, THRESH_FD),
        ("$\\|J_{\\omega,\\text{geom}} - J_{\\omega,\\text{DF}}\\|_\\infty$ (1)", err_fd_w, THRESH_FD),
        ("$\\|J_{\\text{geom}} - J_{\\text{DF}}\\|_\\infty$ (global)", err_fd, THRESH_FD),
        ("$\\|J_{\\text{DF}} - J_{\\text{mj}}\\|_\\infty$ (global)", err_fd_mj, THRESH_FD),
    ]
    for label, arr, thresh in rows:
        status = "PASS" if arr.max() < thresh else "FAIL"
        print(
            f"| {label} | {np.median(arr):.3e} | {np.percentile(arr, 99):.3e} | "
            f"{arr.max():.3e} | {thresh:.0e} | {status} |"
        )

    print("\n=== 2. Cas limites déterministes ===\n")
    print("| Configuration | $\\|J_{\\text{geom}} - J_{\\text{mj}}\\|_\\infty$ | $\\|J_{\\text{geom}} - J_{\\text{DF}}\\|_\\infty$ |")
    print("|---|---:|---:|")
    for label, e_mj, e_fd in edge_results:
        print(f"| `{label}` | {e_mj:.3e} | {e_fd:.3e} |")

    dt_geom, dt_fd, dt_mj = timings_us
    print("\n=== 3. Temps d'exécution moyen par évaluation ===\n")
    print(f"- `jacobian_geometric`    : {dt_geom:.1f} µs / appel")
    print(f"- `jac_difference_finie`  : {dt_fd:.1f} µs / appel")
    print(f"- `mujoco.mj_jacSite`     : {dt_mj:.1f} µs / appel")
    print()


def make_figure_1_distributions(
    err_mj_v: np.ndarray,
    err_mj_w: np.ndarray,
    err_fd_v: np.ndarray,
    err_fd_w: np.ndarray,
    out_path: Path,
):
    """Figure 1 : Distributions en log10 des erreurs max (analytique vs MuJoCo et vs DF)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=300)

    panels = [
        (
            axes[0],
            err_mj_v,
            err_mj_w,
            THRESH_MJ,
            "Analytique vs MuJoCo (mj_jacSite)",
            "$\\log_{10}(\\|J_{\\text{geom}} - J_{\\text{mj}}\\|_\\infty)$",
        ),
        (
            axes[1],
            err_fd_v,
            err_fd_w,
            THRESH_FD,
            f"Analytique vs différences finies ($h = 10^{{{int(np.log10(H_DEFAULT))}}}$)",
            "$\\log_{10}(\\|J_{\\text{geom}} - J_{\\text{DF}}\\|_\\infty)$",
        ),
    ]

    for ax, ev, ew, thresh, title, xlabel in panels:
        log_v = np.log10(np.maximum(ev, LOG_FLOOR))
        log_w = np.log10(np.maximum(ew, LOG_FLOOR))
        lo = min(log_v.min(), log_w.min())
        hi = max(log_v.max(), log_w.max())
        bins = np.linspace(lo, hi, 36)

        ax.hist(log_v, bins=bins, color="#2563eb", alpha=0.68, edgecolor="white", linewidth=0.5, label="$J_v$ (linéaire)")
        ax.hist(log_w, bins=bins, color="#059669", alpha=0.62, edgecolor="white", linewidth=0.5, label="$J_\\omega$ (angulaire)")

        e_all = np.maximum(ev, ew)
        med = np.log10(max(float(np.median(e_all)), LOG_FLOOR))
        mx = np.log10(max(float(e_all.max()), LOG_FLOOR))
        th = np.log10(thresh)

        ax.axvline(med, color="#111827", linestyle="-", linewidth=1.4, label=f"Médiane : {np.median(e_all):.2e}")
        ax.axvline(mx, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Max : {e_all.max():.2e}")
        ax.axvline(th, color="#f59e0b", linestyle=":", linewidth=1.8, label=f"Seuil : {thresh:.0e}")

        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Nombre de configurations")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="center right", fontsize=8.2, frameon=True)

    fig.suptitle(
        f"Validation croisée triple de la Jacobienne géométrique — N = {len(err_mj_v):,} configurations aléatoires",
        fontsize=11.5,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure_2_step_sensitivity(
    Q_sub: np.ndarray,
    dh,
    T0: np.ndarray,
    Tee: np.ndarray,
    out_path: Path,
):
    """Figure 2 : Sensibilité des différences finies centrées au pas h (compromis troncature / arrondi)."""
    h_vals = np.logspace(-11, -1, 41)
    J_ref = [jacobian_geometric(q, dh, T0, Tee) for q in Q_sub]

    med_v, p10_v, p90_v = [], [], []
    med_w, p10_w, p90_w = [], [], []

    for h in h_vals:
        ev = np.empty(len(Q_sub))
        ew = np.empty(len(Q_sub))
        for k, (q, J_an) in enumerate(zip(Q_sub, J_ref)):
            J_fd = jac_difference_finie(q, dh, T0, Tee, h=float(h))
            diff = np.abs(J_fd - J_an)
            ev[k] = diff[:3, :].max()
            ew[k] = diff[3:, :].max()
        med_v.append(np.median(ev))
        p10_v.append(np.percentile(ev, 10))
        p90_v.append(np.percentile(ev, 90))
        med_w.append(np.median(ew))
        p10_w.append(np.percentile(ew, 10))
        p90_w.append(np.percentile(ew, 90))

    med_v, p10_v, p90_v = np.array(med_v), np.array(p10_v), np.array(p90_v)
    med_w, p10_w, p90_w = np.array(med_w), np.array(p10_w), np.array(p90_w)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=300)

    ax.loglog(h_vals, med_v, color="#2563eb", linewidth=2.0, label="$J_v$ (médiane, bande P10–P90)")
    ax.fill_between(h_vals, p10_v, p90_v, color="#2563eb", alpha=0.18)

    ax.loglog(h_vals, med_w, color="#059669", linewidth=2.0, label="$J_\\omega$ (médiane, bande P10–P90)")
    ax.fill_between(h_vals, p10_w, p90_w, color="#059669", alpha=0.18)

    # Pentes théoriques de référence O(h^2) et O(eps / h)
    h_trunc = np.array([1e-4, 1e-1])
    ax.loglog(h_trunc, 0.25 * h_trunc**2, color="#64748b", linestyle="--", linewidth=1.1, label="Pente $O(h^2)$ (troncature)")
    h_round = np.array([1e-11, 1e-7])
    ax.loglog(h_round, 2e-16 / h_round, color="#94a3b8", linestyle="-.", linewidth=1.1, label="Pente $O(\\varepsilon_{\\text{mach}}/h)$ (arrondi)")

    ax.axvline(H_DEFAULT, color="#dc2626", linestyle=":", linewidth=1.7, label=f"Pas retenu ($h = {H_DEFAULT:.0e}$)")
    ax.axhline(THRESH_FD, color="#f59e0b", linestyle=":", linewidth=1.4, label=f"Seuil validation ({THRESH_FD:.0e})")

    ax.set_title(
        f"Sensibilité des différences finies centrées au pas $h$ ({len(Q_sub)} configurations)",
        fontsize=11.0,
    )
    ax.set_xlabel("Pas de perturbation $h$ (rad)")
    ax.set_ylabel("Erreur max $\\|J_{\\text{DF}}(h) - J_{\\text{geom}}\\|_\\infty$")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="upper center", fontsize=8.2, frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_figure_3_trajectory_errors(
    t: np.ndarray,
    traj_err_mj: np.ndarray,
    traj_err_fd: np.ndarray,
    out_path: Path,
):
    """Figure 3 : Stabilité numérique de la Jacobienne le long d'une trajectoire continue q(t)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.4), sharex=True, dpi=300)

    ax1.semilogy(t, np.maximum(traj_err_mj, LOG_FLOOR), color="#2563eb", linewidth=1.4, label="$\\|J_{\\text{geom}}(t) - J_{\\text{mj}}(t)\\|_\\infty$")
    ax1.axhline(THRESH_MJ, color="#f59e0b", linestyle=":", linewidth=1.5, label=f"Seuil ({THRESH_MJ:.0e})")
    ax1.set_ylabel("Erreur vs mj_jacSite")
    ax1.set_ylim(LOG_FLOOR * 0.5, THRESH_MJ * 20)
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="center right", fontsize=8.5)

    ax2.semilogy(t, np.maximum(traj_err_fd, LOG_FLOOR), color="#059669", linewidth=1.4, label=f"$\\|J_{{\\text{{geom}}}}(t) - J_{{\\text{{DF}}}}(t)\\|_\\infty$ ($h = {H_DEFAULT:.0e}$)")
    ax2.axhline(THRESH_FD, color="#f59e0b", linestyle=":", linewidth=1.5, label=f"Seuil ({THRESH_FD:.0e})")
    ax2.set_xlabel("Temps normalisé $t \\in [0, 1]$")
    ax2.set_ylabel("Erreur vs diff. finies")
    ax2.set_ylim(1e-13, THRESH_FD * 20)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(loc="center right", fontsize=8.5)

    fig.suptitle("Évolution des erreurs de la Jacobienne le long d'une trajectoire articulaire $q(t)$", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    robot = SO101()
    dh, T0, Tee = init_fk(robot)
    n_dof = len(dh)

    data = mujoco.MjData(robot.model)
    jacp = np.zeros((3, robot.model.nv), dtype=np.float64)
    jacr = np.zeros((3, robot.model.nv), dtype=np.float64)
    site_id = robot.model.site("gripperframe").id

    # 1. Validation statistique sur N = 1 000 configurations aléatoires
    rng = np.random.default_rng(SEED)
    q_min, q_max = robot.joint_limits[:, 0], robot.joint_limits[:, 1]
    Q_rand = rng.uniform(q_min, q_max, size=(N_SAMPLES, n_dof))

    t0 = time.perf_counter()
    J_geom_list = [jacobian_geometric(q, dh, T0, Tee) for q in Q_rand]
    t1 = time.perf_counter()
    J_fd_list = [jac_difference_finie(q, dh, T0, Tee, h=H_DEFAULT) for q in Q_rand]
    t2 = time.perf_counter()
    J_mj_list = [eval_mujoco_jac(robot, data, jacp, jacr, site_id, q) for q in Q_rand]
    t3 = time.perf_counter()

    timings_us = (
        (t1 - t0) / N_SAMPLES * 1e6,
        (t2 - t1) / N_SAMPLES * 1e6,
        (t3 - t2) / N_SAMPLES * 1e6,
    )

    err_mj_v = np.empty(N_SAMPLES)
    err_mj_w = np.empty(N_SAMPLES)
    err_fd_v = np.empty(N_SAMPLES)
    err_fd_w = np.empty(N_SAMPLES)
    err_fd_mj = np.empty(N_SAMPLES)

    for i, (Jg, Jf, Jm) in enumerate(zip(J_geom_list, J_fd_list, J_mj_list)):
        d_mj = np.abs(Jg - Jm)
        d_fd = np.abs(Jg - Jf)
        err_mj_v[i] = d_mj[:3, :].max()
        err_mj_w[i] = d_mj[3:, :].max()
        err_fd_v[i] = d_fd[:3, :].max()
        err_fd_w[i] = d_fd[3:, :].max()
        err_fd_mj[i] = np.abs(Jf - Jm).max()

    # 2. Cas limites déterministes
    robot.reset()
    q_home = robot.qpos()
    edge_cases = [
        ("q = 0", np.zeros(n_dof)),
        ("home (keyframe)", q_home),
        ("butées min", q_min),
        ("butées max", q_max),
    ]
    edge_results = []
    for label, q in edge_cases:
        Jg = jacobian_geometric(q, dh, T0, Tee)
        Jf = jac_difference_finie(q, dh, T0, Tee, h=H_DEFAULT)
        Jm = eval_mujoco_jac(robot, data, jacp, jacr, site_id, q)
        edge_results.append((
            label,
            float(np.abs(Jg - Jm).max()),
            float(np.abs(Jg - Jf).max()),
        ))

    # 3. Trajectoire articulaire lisse dans les butées
    t = np.linspace(0.0, 1.0, N_TRAJ)
    mid = 0.5 * (q_min + q_max)
    amp = 0.42 * (q_max - q_min)
    freqs = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
    phases = np.array([0.0, 0.7, 1.4, 2.1, 0.4])
    Q_traj = mid + amp * np.sin(2.0 * np.pi * t[:, None] * freqs + phases)

    traj_err_mj = np.empty(N_TRAJ)
    traj_err_fd = np.empty(N_TRAJ)
    for i, q in enumerate(Q_traj):
        Jg = jacobian_geometric(q, dh, T0, Tee)
        Jf = jac_difference_finie(q, dh, T0, Tee, h=H_DEFAULT)
        Jm = eval_mujoco_jac(robot, data, jacp, jacr, site_id, q)
        traj_err_mj[i] = np.abs(Jg - Jm).max()
        traj_err_fd[i] = np.abs(Jg - Jf).max()

    # 4. Assertions de validation
    assert max(err_mj_v.max(), err_mj_w.max()) < THRESH_MJ, "Écart vs mj_jacSite trop élevé"
    assert max(err_fd_v.max(), err_fd_w.max()) < THRESH_FD, "Écart vs différences finies trop élevé"
    assert err_fd_mj.max() < THRESH_FD, "Écart DF vs mj_jacSite trop élevé"

    print_report(err_mj_v, err_mj_w, err_fd_v, err_fd_w, err_fd_mj, edge_results, timings_us)

    # 5. Export des figures 300 DPI
    f1 = OUT_DIR / "fig1_validation_croisee_distributions.png"
    f2 = OUT_DIR / "fig2_sensibilite_pas_h.png"
    f3 = OUT_DIR / "fig3_erreur_trajectoire.png"

    make_figure_1_distributions(err_mj_v, err_mj_w, err_fd_v, err_fd_w, f1)
    make_figure_2_step_sensitivity(Q_rand[:50], dh, T0, Tee, f2)
    make_figure_3_trajectory_errors(t, traj_err_mj, traj_err_fd, f3)

    print("Figures générées :")
    for p in (f1, f2, f3):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
