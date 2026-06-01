"""
Visualizador – estilo do professor (fundo branco, scatter inset, barras coloridas por área).
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.collections import PatchCollection
from app.utils import A_VALS

# ── Mapeamento área → cor (igual ao exemplo do professor) ─────────────────────
_A_COLOR = {3e-4: '#1f77b4', 4e-4: '#2ca02c', 5e-4: '#d62728'}
_A_LABEL = {
    3e-4: r'$A_1 = 3\times10^{-4}\ \mathrm{m}^2$',
    4e-4: r'$A_2 = 4\times10^{-4}\ \mathrm{m}^2$',
    5e-4: r'$A_3 = 5\times10^{-4}\ \mathrm{m}^2$',
}
_NODE_NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'H', 'G']
_LOADS_T6   = [(5, 70, 'F'), (6, 10, 'H'), (7, 40, 'G'), (4, 10, 'E')]


def _bar_lw(area):
    """Espessura de linha proporcional à área."""
    idx = {3e-4: 0, 4e-4: 1, 5e-4: 2}.get(round(area, 10), 1)
    return 1.8 + idx * 1.4


def _draw_pin(ax, pos, size=0.18):
    x, y = pos
    tri = plt.Polygon(
        [[x, y], [x - size, y - size*1.6], [x + size, y - size*1.6]],
        closed=True, facecolor='dimgray', edgecolor='black', linewidth=0.8, zorder=1
    )
    ax.add_patch(tri)
    ax.plot([x - size*1.5, x + size*1.5], [y - size*1.6, y - size*1.6],
            'k-', linewidth=2, zorder=1)


def _draw_roller(ax, pos, size=0.18):
    x, y = pos
    tri = plt.Polygon(
        [[x, y], [x - size, y - size*1.6], [x + size, y - size*1.6]],
        closed=True, facecolor='dimgray', edgecolor='black', linewidth=0.8, zorder=1
    )
    ax.add_patch(tri)
    for dx in [-size*0.7, size*0.7]:
        c = plt.Circle((x + dx, y - size*1.6 - size*0.55), size*0.35,
                        color='dimgray', zorder=1)
        ax.add_patch(c)
    ax.plot([x - size*1.8, x + size*1.8], [y - size*1.6 - size*1.1, y - size*1.6 - size*1.1],
            'k-', linewidth=1.5, zorder=1)


def plot_optimal_truss(
    scatter_history, best_result, gen_num,
    savepath='optimal_truss.png'
):
    """
    Gera figura estilo professor com treliça ótima.
    """
    fit, m, dc, N, sig, comps, areas, nos, barras = best_result
    span = nos[4, 0] - nos[0, 0]

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    # ── Título ────────────────────────────────────────────────────────────────
    fig.text(0.5, 0.97,
             f'Genetic_Algorithm _Optimization _Truss (Gen:{gen_num})',
             ha='center', va='top', fontsize=13, fontweight='bold',
             bbox=dict(boxstyle='square,pad=0.4', facecolor='white',
                       edgecolor='black', linewidth=1.2))

    fig.text(0.5, 0.905,
             'Prof. Rubel; rcruzneto@uea.edu.br',
             ha='center', va='top', fontsize=9, color='gray')

    # ── Barras (coloridas por área) ───────────────────────────────────────────
    for k, (i, j) in enumerate(barras):
        x = [nos[i, 0], nos[j, 0]]
        y = [nos[i, 1], nos[j, 1]]
        area = round(float(areas[k]), 10)
        color = _A_COLOR.get(area, '#888888')
        ax.plot(x, y, color=color, linewidth=_bar_lw(area),
                solid_capstyle='round', zorder=3)

    # ── Nós ───────────────────────────────────────────────────────────────────
    ax.scatter(nos[:, 0], nos[:, 1], s=55, color='black', zorder=6)

    # Rótulos dos nós (posição relativa ao span)
    span_ = nos[4, 0] - nos[0, 0]
    off_y = span_ * 0.035  # offset vertical proporcional
    off_x_top = span_ * 0.04
    for k, (nx, ny) in enumerate(nos):
        if k < 5:  # nós da base
            ax.text(nx, ny - off_y * 2.5, _NODE_NAMES[k],
                    ha='center', va='top', fontsize=11, fontweight='bold', zorder=7)
        else:      # nós do topo
            ax.text(nx - off_x_top, ny + off_y * 1.5, _NODE_NAMES[k],
                    ha='right', va='bottom', fontsize=11, fontweight='bold', zorder=7)

    # ── Apoios ────────────────────────────────────────────────────────────────
    _draw_pin(ax, nos[0])
    _draw_roller(ax, nos[4])

    # ── Setas de carga ────────────────────────────────────────────────────────
    F_max = 70.0
    arrow_scale = max(nos[:, 1].max(), 1.5) * 0.55  # escala visual
    for node_idx, F_kN, label in _LOADS_T6:
        nx, ny = nos[node_idx]
        length = arrow_scale * (F_kN / F_max)
        ax.annotate(
            '', xy=(nx, ny), xytext=(nx, ny + length),
            arrowprops=dict(arrowstyle='->', color='black',
                            lw=1.4, mutation_scale=14),
            zorder=8
        )
        ax.text(nx + 0.15, ny + length * 0.55,
                f'{F_kN:.0f} kN', fontsize=9, va='center', zorder=8)

    # ── "OPTIMAL TRUSS" ───────────────────────────────────────────────────────
    ax.text(0.60, 0.72, 'TRELIÇA ÓTIMA',
            transform=ax.transAxes, fontsize=18, color='red',
            fontweight='bold', ha='center', va='center', zorder=9)

    # ── Caixa de informações ──────────────────────────────────────────────────
    info = f'↓ δ (nó C): {dc:.2f} mm\nm: {m:.1f} kg'
    ax.text(0.36, 0.22, info,
            transform=ax.transAxes, fontsize=12, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                      edgecolor='black', linewidth=1.2, alpha=0.95),
            zorder=9)

    # ── Legenda de áreas ──────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color=_A_COLOR[a], label=_A_LABEL[a])
        for a in [3e-4, 4e-4, 5e-4]
    ]
    ax.legend(handles=legend_handles, loc='upper right',
              fontsize=10, framealpha=0.95, edgecolor='black',
              handlelength=2.5)

    # ── Scatter inset (canto superior esquerdo, menor e mais acima) ──────────
    # [left, bottom, width, height] em coordenadas de eixo (0-1)
    ax_ins = ax.inset_axes([0.02, 0.63, 0.20, 0.30])
    ax_ins.set_facecolor('white')
    for spine in ax_ins.spines.values():
        spine.set_edgecolor('gray')

    if scatter_history:
        all_m, all_d = [], []
        for frame in scatter_history:
            for (mm, dd) in frame:
                if 50 < mm < 300 and 0 < dd < 50:
                    all_m.append(mm)
                    all_d.append(dd)
        if all_m:
            ax_ins.scatter(all_m, all_d, s=10, color='gray',
                           alpha=0.45, zorder=1, label='Indiv.')
        ax_ins.scatter([m], [dc], s=55, color='#1f77b4',
                       zorder=4, label='Fittest Indiv.')

    ax_ins.set_xlabel('Massa da treliça (kg)', fontsize=6.5)
    ax_ins.set_ylabel('Deform. nó C (mm)', fontsize=6.5, labelpad=1)
    ax_ins.set_title('')
    ax_ins.tick_params(axis='both', labelsize=6, pad=2)
    # Afasta os números do eixo Y para não sobrepor o rótulo
    ax_ins.yaxis.set_tick_params(pad=1)
    plt.setp(ax_ins.get_yticklabels(), fontsize=6)
    ax_ins.legend(fontsize=6, loc='upper right', handletextpad=0.3,
                  borderpad=0.4, labelspacing=0.2)
    ax_ins.grid(True, alpha=0.3, linewidth=0.5)

    # ── Eixos principais ──────────────────────────────────────────────────────
    h_max = nos[:, 1].max()
    xpad  = max(span * 0.12, 0.7)
    ypad  = max(h_max * 0.6, 0.8)
    ax.set_xlim(nos[:, 0].min() - xpad, nos[:, 0].max() + xpad)
    ax.set_ylim(-ypad, h_max + ypad * 1.6)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)', fontsize=11)
    ax.set_ylabel('y (m)', fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.2, linewidth=0.6)

    # Escala x – rótulos nos nós do chord inferior
    ax.set_xticks(nos[:5, 0])
    ax.set_xticklabels([f'{v:.0f}' for v in nos[:5, 0]])

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(savepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Figura salva → '{savepath}']")
