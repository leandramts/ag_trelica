import numpy as np

# ── Propriedades do aço ASTM A36 ──────────────────────────────────────────────
RHO   = 7870.0     # kg/m³
E     = 200.0e6    # kN/m²  (200 GPa)
SIGMA_ADM = 150.0  # MPa (σE=300 MPa, Sg=2)

# ── Variáveis discretas (índices 0,1,2) ───────────────────────────────────────
L_VALS = np.array([1.0, 2.0, 3.0])    # m
A_VALS = np.array([3e-4, 4e-4, 5e-4]) # m²

# ── Carregamento T6 – Assimétrico (em kN) ─────────────────────────────────────
# Nós: A=0, B=1, C=2, D=3, E=4 (base); F=5, H=6, G=7 (topo)
FORCAS_REAIS = [
    (5, 0.0, -70.0),  # F: Fa = 70 kN ↓
    (6, 0.0, -10.0),  # H: F3 = 10 kN ↓
    (7, 0.0, -40.0),  # G: F4 = 40 kN ↓
    (4, 0.0, -10.0),  # E: F5 = 10 kN ↓
]
# Carga virtual unitária em C para cálculo do deslocamento (trabalho virtual)
FORCAS_VIRT = [(2, 0.0, -1.0)]


def geometria(lens):
    """
    Monta geometria da treliça a partir dos comprimentos variáveis.
    lens = [l1, l2, l3, l4, l6, l8, l10]

    Barras (1-indexadas conforme o enunciado):
     1:A-B, 2:B-C, 3:C-D, 4:D-E (chord inf.)
     5:A-F, 6:B-F, 7:F-C       (lado esq.)
     8:C-H, 9:C-G, 10:D-G      (centro / dir.)
    11:G-E, 12:F-H, 13:H-G     (diag. dir. / chord sup.)
    """
    l1, l2, l3, l4, l6, l8, l10 = lens
    x = np.cumsum([0.0, l1, l2, l3, l4])

    nos = np.array([
        [x[0], 0.0],   # 0 A
        [x[1], 0.0],   # 1 B
        [x[2], 0.0],   # 2 C
        [x[3], 0.0],   # 3 D
        [x[4], 0.0],   # 4 E
        [x[1], l6 ],   # 5 F
        [x[2], l8 ],   # 6 H
        [x[3], l10],   # 7 G
    ], dtype=float)

    barras = np.array([
        [0, 1], [1, 2], [2, 3], [3, 4],   # 1-4
        [0, 5], [1, 5],                    # 5-6
        [5, 2], [2, 6], [2, 7], [3, 7],   # 7-10
        [7, 4], [5, 6], [6, 7],            # 11-13
    ])

    comps, cosenos = [], []
    for i, j in barras:
        d = nos[j] - nos[i]
        L = np.linalg.norm(d)
        comps.append(L)
        cosenos.append(d / L)

    return nos, barras, np.array(comps), np.array(cosenos)


def resolver(nos, barras, cosenos, forcas):
    """
    Método das rigidezes (determinado): resolve N em cada barra.
    Apoios: pino em A (RAX, RAY) + rolete em E (REY).
    Retorna forças axiais N [kN]  (+ = tração, – = compressão).
    """
    nn, nb = len(nos), len(barras)
    A = np.zeros((2 * nn, nb + 3))
    for k, (i, j) in enumerate(barras):
        cx, cy = cosenos[k]
        A[2*i,   k] =  cx;  A[2*i+1,   k] =  cy
        A[2*j,   k] = -cx;  A[2*j+1,   k] = -cy
    # RAX @ nó 0 (dir. x)
    A[0, nb]     = 1.0
    # RAY @ nó 0 (dir. y)
    A[1, nb + 1] = 1.0
    # REY @ nó 4 (dir. y)
    A[2*4 + 1, nb + 2] = 1.0

    P = np.zeros(2 * nn)
    for node, fx, fy in forcas:
        P[2*node]     += fx
        P[2*node + 1] += fy

    sol = np.linalg.solve(A, -P)
    return sol[:nb]


def delta_c(barras, comps, areas, N_real, N_virt):
    """
    Deslocamento vertical em C pelo método do trabalho virtual [mm].
    δ = Σ (N_real · N_virt · L) / (E · A)
    """
    d = sum(
        N_real[k] * N_virt[k] * comps[k] / (E * areas[k])
        for k in range(len(barras))
    )
    return d * 1000.0   # m → mm


def tensoes_mpa(N, areas):
    """Tensões axiais em MPa: σ = |N|/A (kN/m²) / 1000."""
    return np.abs(N) / areas / 1000.0


def massa_kg(comps, areas):
    """Massa total da treliça [kg] = ρ · Σ(L·A)."""
    return float(RHO * np.dot(comps, areas))
