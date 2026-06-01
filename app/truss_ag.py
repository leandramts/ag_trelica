"""
Algoritmo Genético – Otimização de Treliça T6 (objetivo único)
==============================================================
Cromossomo (20 genes inteiros, cada ∈ {0,1,2}):
  genes 0-6  → índices de comprimento para [l1,l2,l3,l4,l6,l8,l10]
               L_VALS[idx] ∈ {1m, 2m, 3m}
  genes 7-19 → índices de área para [A1..A13]
               A_VALS[idx] ∈ {3e-4, 4e-4, 5e-4} m²

Função Fitness (maximizar):
  Fitness = 1 / (0.1·m[kg] + |Δc|[mm] + penalidades)

Penalidades (método das penalidades exteriores):
  P_tensao = P1 · Σ max(0, σi – σadm)²    [σ em MPa, σadm=150 MPa]
  P_vao    = P2 · max(0, 8.0 – vão)²       [vão = l1+l2+l3+l4 ≥ 8 m]
"""
import numpy as np
from app.utils import (
    L_VALS, A_VALS,
    FORCAS_REAIS, FORCAS_VIRT,
    SIGMA_ADM,
    geometria, resolver, delta_c, tensoes_mpa, massa_kg,
)

P1 = 2000.0   # coeficiente de penalidade – tensão
P2 = 5000.0   # coeficiente de penalidade – vão mínimo


class TrussAG:
    def __init__(
        self,
        tam_populacao: int = 300,
        num_geracoes:  int = 200,
        p_crossover:   float = 0.85,
        p_mutacao:     float = 0.04,
        frac_elite:    float = 0.05,
        tour_k:        int = 3,
    ):
        self.tam_pop   = tam_populacao
        self.num_gen   = num_geracoes
        self.p_cross   = p_crossover
        self.p_mut     = p_mutacao
        self.n_elite   = max(2, int(tam_populacao * frac_elite))
        self.tour_k    = tour_k

        self.N_LEN   = 7   # genes de comprimento
        self.N_AREA  = 13  # genes de área
        self.N_GENES = self.N_LEN + self.N_AREA  # 20

        # Inicializa população aleatória
        self.pop = np.random.randint(0, 3, (tam_populacao, self.N_GENES))

        # Histórico para visualização
        self.hist_scatter  = []  # [(m, dc), ...] por geração
        self.hist_best     = []  # melhor cromossomo por geração

    # ── Decodificação ────────────────────────────────────────────────────────
    def decodificar(self, chrom):
        lens  = L_VALS[chrom[:self.N_LEN]]   # shape (7,)
        areas = A_VALS[chrom[self.N_LEN:]]   # shape (13,)
        return lens, areas

    # ── Avaliação ────────────────────────────────────────────────────────────
    def avaliar(self, chrom):
        """
        Retorna (fitness, massa, delta_c, N, sigma, comps, areas, nos, barras).
        Em caso de falha numérica devolve fitness=0 e demais campos None.
        """
        lens, areas = self.decodificar(chrom)
        vao = float(np.sum(lens[:4]))

        try:
            nos, barras, comps, cos = geometria(lens)
            N  = resolver(nos, barras, cos, FORCAS_REAIS)
            Nv = resolver(nos, barras, cos, FORCAS_VIRT)

            dc   = abs(delta_c(barras, comps, areas, N, Nv))
            m    = massa_kg(comps, areas)
            sig  = tensoes_mpa(N, areas)

            # ── Penalidades (método das penalidades exteriores) ─────────────
            pen_tensao = P1 * float(np.sum(np.maximum(0.0, sig - SIGMA_ADM) ** 2))
            pen_vao    = P2 * max(0.0, 8.0 - vao) ** 2
            pen_total  = pen_tensao + pen_vao

            fit = 1.0 / (0.1 * m + dc + pen_total)
            return fit, m, dc, N, sig, comps, areas, nos, barras

        except Exception:
            return 0.0, 1e9, 1e9, None, None, None, None, None, None

    # ── Seleção por torneio ───────────────────────────────────────────────────
    def _torneio(self, fits):
        idx = np.random.choice(self.tam_pop, self.tour_k, replace=False)
        return self.pop[idx[np.argmax(fits[idx])]].copy()

    # ── Crossover de ponto único ──────────────────────────────────────────────
    def _crossover(self, p1, p2):
        if np.random.rand() < self.p_cross:
            pt = np.random.randint(1, self.N_GENES)
            return (np.concatenate([p1[:pt], p2[pt:]]),
                    np.concatenate([p2[:pt], p1[pt:]]))
        return p1.copy(), p2.copy()

    # ── Mutação uniforme discreta ─────────────────────────────────────────────
    def _mutar(self, chrom):
        mask = np.random.rand(self.N_GENES) < self.p_mut
        chrom[mask] = np.random.randint(0, 3, int(mask.sum()))
        return chrom

    # ── Loop principal ────────────────────────────────────────────────────────
    def iniciar(self):
        best_fit   = -np.inf
        best_chrom = None
        best_res   = None

        for gen in range(self.num_gen):
            # Avalia toda a população uma única vez por geração
            resultados = [self.avaliar(c) for c in self.pop]
            fits = np.array([r[0] for r in resultados])

            # Registra scatter (massa vs deslocamento) de todos os indivíduos
            scatter = [
                (r[1], r[2])
                for r in resultados
                if r[1] < 1e8 and r[2] < 1e8
            ]
            self.hist_scatter.append(scatter)

            # Melhor da geração
            bi = int(np.argmax(fits))
            if fits[bi] > best_fit:
                best_fit   = fits[bi]
                best_chrom = self.pop[bi].copy()
                best_res   = resultados[bi]

            self.hist_best.append(best_chrom.copy())

            r = best_res
            if r is not None and r[4] is not None:
                print(
                    f"Gen {gen+1:3d}/{self.num_gen} | "
                    f"Fitness={fits[bi]:.5f} | "
                    f"m={r[1]:.1f} kg | "
                    f"Δc={r[2]:.2f} mm | "
                    f"σmax={r[4].max():.1f} MPa | "
                    f"vão={float(np.sum(r[5][:4])):.0f} m"
                )
            else:
                print(f"Gen {gen+1:3d}/{self.num_gen} | Fitness={fits[bi]:.5f}")

            # ── Nova população ────────────────────────────────────────────
            ordem = np.argsort(fits)[::-1]
            nova_pop = [self.pop[i].copy() for i in ordem[:self.n_elite]]

            while len(nova_pop) < self.tam_pop:
                f1, f2 = self._crossover(
                    self._torneio(fits), self._torneio(fits)
                )
                nova_pop.append(self._mutar(f1))
                if len(nova_pop) < self.tam_pop:
                    nova_pop.append(self._mutar(f2))

            self.pop = np.array(nova_pop[:self.tam_pop])

        print(f"\n=== Evolução concluída. Melhor fitness global: {best_fit:.6f} ===")
        return best_chrom, best_res
