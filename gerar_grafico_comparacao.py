import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# Mesmos dados e paleta categórica usados no artifact HTML (comparacao_pipelines_sdr.html)
PIPELINES = [
    ("cnn", "CNN (mistura crua)", "#2a78d6"),
    ("ica", "ICA sozinho", "#eb6834"),
    ("integrado", "Integrado (ICA→CNN, sem retreino)", "#1baf7a"),
    ("pos_ica", "CNN pós-ICA (retreinada)", "#eda100"),
]

GRUPOS = [
    ("Trompete", {"cnn": (8.89, 1.99), "ica": (44.34, 10.28), "integrado": (-2.77, 8.48), "pos_ica": (-1.82, 11.09)}),
    ("Violino", {"cnn": (16.01, 2.19), "ica": (32.88, 6.34), "integrado": (10.54, 6.28), "pos_ica": (17.66, 9.43)}),
]

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

fig, ax = plt.subplots(figsize=(9, 5.6), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

bar_w = 0.19
gap = 0.02
n_pipelines = len(PIPELINES)
group_positions = np.arange(len(GRUPOS))

for pi, (key, label, color) in enumerate(PIPELINES):
    offset = (pi - (n_pipelines - 1) / 2) * (bar_w + gap)
    xs = group_positions + offset
    means = [GRUPOS[gi][1][key][0] for gi in range(len(GRUPOS))]
    stds = [GRUPOS[gi][1][key][1] for gi in range(len(GRUPOS))]

    bars = ax.bar(xs, means, width=bar_w, color=color, zorder=3, label=label)
    ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=TEXT_SECONDARY,
                elinewidth=1.3, capsize=4, capthick=1.3, alpha=0.8, zorder=4)

    for x, m, s in zip(xs, means, stds):
        va = "bottom" if m >= 0 else "top"
        label_y = m + s + 1.5 if m >= 0 else m - s - 1.5
        ax.text(x, label_y, f"{m:+.1f}", ha="center", va=va,
                fontsize=8.5, color=TEXT_SECONDARY)

# eixo Y: linhas de grade limpas a cada 20 dB
ax.set_ylim(-22, 62)
ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
ax.grid(axis="y", color=GRIDLINE, linewidth=1, zorder=0)
ax.axhline(0, color=BASELINE, linewidth=1, zorder=1)

for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)

ax.set_xticks(group_positions)
ax.set_xticklabels([g[0] for g in GRUPOS], fontsize=12, fontweight="bold", color=TEXT_SECONDARY)
ax.tick_params(axis="x", length=0, pad=10)
ax.tick_params(axis="y", colors=TEXT_MUTED, labelsize=9.5, length=0)
ax.set_ylabel("SDR médio (dB)", fontsize=10.5, color=TEXT_SECONDARY)

ax.set_title("SDR médio por pipeline de separação de fontes", fontsize=15, fontweight="600",
             color=TEXT_PRIMARY, pad=18, loc="left")
fig.text(0.085, 0.915, "200 amostras do dataset sintético (trompete + violino)  ·  barras = média, linhas = ±1 desvio padrão",
          fontsize=10, color=TEXT_SECONDARY)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False,
          fontsize=9.5, labelcolor=TEXT_SECONDARY, handlelength=1.2, handleheight=1.2)

fig.tight_layout(rect=(0, 0.06, 1, 0.9))
fig.savefig("comparacao_pipelines_sdr.png", facecolor="white", bbox_inches="tight")
print("Salvo em comparacao_pipelines_sdr.png")
