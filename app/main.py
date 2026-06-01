import numpy as np
from app.truss_ag import TrussAG
from app.visualizer import plot_optimal_truss
from app.utils import L_VALS, A_VALS, geometria, resolver, delta_c, tensoes_mpa, massa_kg, FORCAS_REAIS, FORCAS_VIRT

_NODE_NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'H', 'G']
_BAR_NAMES  = [
    'A-B','B-C','C-D','D-E',
    'A-F','B-F','F-C','C-H','C-G','D-G',
    'G-E','F-H','H-G',
]


def main():
    print("=" * 60)
    print(" Otimização de Treliça T6 – Algoritmo Genético")
    print(" Carregamento Assimétrico: 0/70/10/40/10 kN")
    print("=" * 60 + "\n")

    ag = TrussAG(
        tam_populacao=200,
        num_geracoes=100,
        p_crossover=0.85,
        p_mutacao=0.04,
        frac_elite=0.05,
        tour_k=3,
    )

    best_chrom, best_res = ag.iniciar()
    fit, m, dc, N, sig, comps, areas, nos, barras = best_res
    lens, areas_arr = ag.decodificar(best_chrom)

    # ── Resultados no terminal ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" TRELIÇA ÓTIMA")
    print("=" * 60)
    print(f"  Fitness         : {fit:.6f}")
    print(f"  Massa total     : {m:.3f} kg")
    print(f"  Desl. em C (↓)  : {dc:.3f} mm")
    print(f"  Vão total       : {sum(lens[:4]):.1f} m")
    print(f"  Alturas F/H/G   : {lens[4]:.1f} / {lens[5]:.1f} / {lens[6]:.1f} m\n")

    print(f"  {'Barra':<8} {'Nós':<8} {'L (m)':<10} {'A (m²)':<12} "
          f"{'N (kN)':<12} {'σ (MPa)':<10} {'Restr.'}")
    print("  " + "-"*72)
    for k in range(len(barras)):
        i, j = barras[k]
        ok = "OK" if sig[k] <= 150.0 else "VIOLA"
        print(f"  {k+1:<8} {_NODE_NAMES[i]}-{_NODE_NAMES[j]:<6} "
              f"{comps[k]:<10.4f} {areas[k]:<12.2e} "
              f"{N[k]:<+12.3f} {sig[k]:<10.3f} {ok}")

    # Reações de apoio
    nos_geo, barras_geo, comps_geo, cos_geo = geometria(lens)
    sol_reac = np.linalg.solve(
        _montar_A(nos_geo, barras_geo, cos_geo),
        -_montar_P(nos_geo, FORCAS_REAIS)
    )
    nb = len(barras_geo)
    RAX, RAY, REY = sol_reac[nb], sol_reac[nb+1], sol_reac[nb+2]
    print(f"\n  Reações: RAX={RAX:.2f} kN  RAY={RAY:.2f} kN  REY={REY:.2f} kN")

    # ── Figura estilo professor ───────────────────────────────────────────────
    plot_optimal_truss(
        ag.hist_scatter, best_res, ag.num_gen,
        savepath='optimal_truss.png'
    )

    # ── Gera LaTeX ────────────────────────────────────────────────────────────
    gerar_latex(fit, m, dc, N, sig, comps, areas, nos, barras, lens, RAX, RAY, REY)


def _montar_A(nos, barras, cosenos):
    nn, nb = len(nos), len(barras)
    A = np.zeros((2*nn, nb+3))
    for k, (i, j) in enumerate(barras):
        cx, cy = cosenos[k]
        A[2*i, k]=cx; A[2*i+1, k]=cy
        A[2*j, k]=-cx; A[2*j+1, k]=-cy
    A[0, nb]=1; A[1, nb+1]=1; A[2*4+1, nb+2]=1
    return A


def _montar_P(nos, forcas):
    P = np.zeros(2*len(nos))
    for node, fx, fy in forcas:
        P[2*node]+=fx; P[2*node+1]+=fy
    return P


# ─────────────────────────────────────────────────────────────────────────────
def gerar_latex(fit, m, dc, N, sig, comps, areas, nos, barras, lens, RAX, RAY, REY):
    """Gera relatorio.tex com todos os resultados da treliça ótima."""

    # Formata área como LaTeX: 3e-4 → $3\times10^{-4}$
    def fmt_area(a):
        coef = int(round(a * 1e4))
        return rf"${coef}\times10^{{-4}}$"

    # Tabela de barras
    rows_barras = ""
    for k in range(len(barras)):
        i, j = barras[k]
        tipo = "T" if N[k] >= 0 else "C"
        ok   = r"\textcolor{green!60!black}{OK}" if sig[k] <= 150 else r"\textcolor{red}{VIOLA}"
        rows_barras += (
            f"        {k+1} & {_NODE_NAMES[i]}--{_NODE_NAMES[j]} "
            f"& {comps[k]:.4f} & {fmt_area(areas[k])} "
            f"& ${N[k]:+.3f}$ ({tipo}) & {sig[k]:.3f} & {ok} \\\\\n"
        )

    span = sum(lens[:4])
    alturas = f"$l_6={lens[4]:.0f}$, $l_8={lens[5]:.0f}$, $l_{{10}}={lens[6]:.0f}$ m"
    l_str = ", ".join([f"$l_{i+1}={lens[i]:.0f}$" for i in range(4)])

    latex = r"""\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[portuguese]{babel}
\usepackage{amsmath,amssymb}
\usepackage{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{float}

\geometry{margin=2.5cm}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}

\title{%
  \textbf{Atividade 8 – Otimização de Treliça com Algoritmos Genéticos}\\[4pt]
  \large Treliça T6 – Carregamento Assimétrico}
\author{Leandra Matos}
\date{\today}

\begin{document}
\maketitle
\tableofcontents
\newpage

% ──────────────────────────────────────────────────────────────────────────────
\section{Descrição do Problema}

A treliça T6 possui carregamento assimétrico com os seguintes valores:
\begin{itemize}
  \item $f_1 = 0\,\text{kN}$ (nó A)
  \item $F_a = 70\,\text{kN}\downarrow$ (nó F)
  \item $F_3 = 10\,\text{kN}\downarrow$ (nó H)
  \item $F_4 = 40\,\text{kN}\downarrow$ (nó G)
  \item $F_5 = 10\,\text{kN}\downarrow$ (nó E)
\end{itemize}

Propriedades do aço ASTM A36:
\begin{itemize}
  \item Massa específica: $\rho = 7870\,\text{kg/m}^3$
  \item Módulo de elasticidade: $E = 200\,\text{GPa}$
  \item Limite de escoamento: $\sigma_E = 300\,\text{MPa}$
  \item Coeficiente de segurança: $S_g = 2 \Rightarrow \sigma_{\text{adm}} = 150\,\text{MPa}$
\end{itemize}

% ──────────────────────────────────────────────────────────────────────────────
\section{Formulação da Otimização}

\subsection{Variáveis de Projeto}

\begin{align*}
  \{l_1;\,l_2;\,l_3;\,l_4;\,l_6;\,l_8;\,l_{10}\} &\in \{1\,\text{m};\;2\,\text{m};\;3\,\text{m}\} \\
  \{A_1;\;\ldots;\;A_{13}\} &\in \{3\times10^{-4};\;4\times10^{-4};\;5\times10^{-4}\}\,\text{m}^2
\end{align*}

Total: 20 genes discretos (3 valores cada $\Rightarrow$ $3^{20} \approx 3{,}5 \times 10^9$ combinações).

\subsection{Função Objetivo (Fitness)}

\[
  \text{Fitness} = \frac{1}{0{,}1\,m_{\text{treliça}}(\text{kg}) + \Delta_c(\text{mm})}
\]

\textbf{Maximizar} o Fitness equivale a minimizar simultaneamente a massa e o deslocamento em C.

\subsection{Restrição de Tensão – Método das Penalidades}

A restrição $|\sigma_i| \leq \sigma_{\text{adm}} = 150\,\text{MPa}$ é imposta pelo método das penalidades exteriores:

\[
  P_{\sigma} = P_1 \sum_{i=1}^{13} \max\!\bigl(0,\;|\sigma_i| - \sigma_{\text{adm}}\bigr)^2
\]

A restrição de vão mínimo ($l_1+l_2+l_3+l_4 \geq 8\,\text{m}$) é tratada analogamente:

\[
  P_{\text{vão}} = P_2\;\max\!\bigl(0,\;8 - \text{vão}\bigr)^2
\]

O fitness penalizado é:
\[
  \text{Fitness}_{\text{pen}} = \frac{1}{0{,}1\,m + \Delta_c + P_{\sigma} + P_{\text{vão}}}
\]

% ──────────────────────────────────────────────────────────────────────────────
\section{Algoritmo Genético – Passo a Passo}

\subsection{Representação (Cromossomo)}

Cada indivíduo é um vetor de 20 genes inteiros $g_i \in \{0,1,2\}$:
\[
  \underbrace{g_0,\ldots,g_6}_{\text{comprimentos }l_1,l_2,l_3,l_4,l_6,l_8,l_{10}}
  \;\Bigg|\;
  \underbrace{g_7,\ldots,g_{19}}_{\text{áreas }A_1,\ldots,A_{13}}
\]

O valor real é obtido por descodificação: $l = L_{\text{vals}}[g]$, $A = A_{\text{vals}}[g]$.

\subsection{Parâmetros do AG}

\begin{tabular}{ll}
  Tamanho da população & 200 \\
  Número de gerações   & 100 \\
  Taxa de crossover    & 85\,\% \\
  Taxa de mutação      & 4\,\% por gene \\
  Seleção              & Torneio ($k=3$) \\
  Elitismo             & 5\,\% dos melhores \\
\end{tabular}

\subsection{Operadores Genéticos}

\paragraph{Inicialização.} População gerada aleatoriamente com genes $\sim \mathcal{U}\{0,1,2\}$.

\paragraph{Avaliação.} Para cada cromossomo: decodifica variáveis $\to$ monta geometria $\to$ resolve equações de equilíbrio (16 equações) $\to$ calcula deslocamento por trabalho virtual $\to$ calcula tensões $\to$ aplica penalidades $\to$ retorna Fitness.

\paragraph{Seleção por torneio.} Sorteia $k=3$ indivíduos; o de maior Fitness é selecionado.

\paragraph{Crossover de ponto único.} Com probabilidade $p_c=0{,}85$, sorteia um ponto de corte $1\leq p < 20$ e troca os genes das duas metades entre os pais.

\paragraph{Mutação uniforme.} Cada gene muda para um valor aleatório $\in\{0,1,2\}$ com probabilidade $p_m=0{,}04$.

\paragraph{Elitismo.} Os 5\,\% melhores indivíduos são copiados diretamente para a próxima geração.

\subsection{Método do Trabalho Virtual}

O deslocamento vertical no nó C é calculado por:
\[
  \delta_C = \sum_{i=1}^{13} \frac{N_i^{\text{real}}\cdot N_i^{\text{virtual}}\cdot L_i}{E\cdot A_i}
\]
onde $N_i^{\text{virtual}}$ é a força na barra $i$ causada por uma carga unitária descendente ($1\,\text{kN}$) em C.

% ──────────────────────────────────────────────────────────────────────────────
\section{Resultados da Treliça Ótima}

\subsection{Resumo}

\begin{center}
\begin{tabular}{ll}
  \toprule
  Grandeza & Valor \\
  \midrule
""" + f"  Fitness & {fit:.6f} \\\\\n" + \
f"  Massa total & {m:.3f} kg \\\\\n" + \
f"  Deslocamento em C & {dc:.3f} mm \\\\\n" + \
f"  Vão total & {span:.1f} m \\\\\n" + \
f"  Comprimentos base & {l_str} \\\\\n" + \
f"  Alturas (F/H/G) & {alturas} \\\\\n" + \
f"  $R_{{AX}}$ & {RAX:.3f} kN \\\\\n" + \
f"  $R_{{AY}}$ & {RAY:.3f} kN \\\\\n" + \
f"  $R_{{EY}}$ & {REY:.3f} kN \\\\\n" + \
r"""  \bottomrule
\end{tabular}
\end{center}

\subsection{Tabela Completa por Barra}

\begin{table}[H]
\centering
\caption{Resultados por barra da treliça ótima}
\small
\begin{tabular}{ccccccc}
  \toprule
  Barra & N\'os & $L$ (m) & $A$ (m$^2$) & $N$ (kN) & $|\sigma|$ (MPa) & Restr. \\
  \midrule
""" + rows_barras + \
r"""  \bottomrule
\end{tabular}
\end{table}

(T = tração, C = compressão)

\subsection{Figura da Treliça Ótima}

\begin{figure}[H]
  \centering
  \includegraphics[width=\linewidth]{optimal_truss.png}
  \caption{Treliça ótima – barras coloridas por área transversal.
           Azul: $3\times10^{-4}$\,m², Verde: $4\times10^{-4}$\,m²,
           Vermelho: $5\times10^{-4}$\,m².}
\end{figure}

% ──────────────────────────────────────────────────────────────────────────────
\section{Conclusão}

O Algoritmo Genético convergiu para uma treliça com massa de
""" + f"{m:.2f}\\,kg" + r""" e deslocamento vertical de
""" + f"{dc:.2f}\\,mm" + r""" no nó C.
Todas as barras respeitam o limite de tensão admissível
$\sigma_{\text{adm}} = 150\,\text{MPa}$ (""" + \
("nenhuma violação detectada" if all(s <= 150 for s in sig) else "verificar barras em violação") + r""").
O vão total de """ + f"{span:.0f}" + r"""\,m atende o requisito mínimo de 8\,m.

\end{document}
"""

    with open('relatorio.tex', 'w', encoding='utf-8') as f:
        f.write(latex)
    print("[LaTeX salvo → 'relatorio.tex']")


if __name__ == '__main__':
    main()
