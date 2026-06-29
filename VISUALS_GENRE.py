
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns

KEYWORDS = ['boundaries', 'gaslight', 'gatekeeping',
            'love bombing', 'projection', 'safe space', 'toxic', 'trauma','trigger']

C = {
    'ink':    '#0D0D0D',
    'slate':  '#1C2B3A',
    'mist':   '#E8A838',
    'accent': '#C0392B',
    'bg':     '#FAFAFA',
    'sna_bg': '#2D3B2E',
    'rule':   '#D5DCE4',
}

rcParams['font.family']        = 'DejaVu Sans'
rcParams['axes.spines.top']    = False
rcParams['axes.spines.right']  = False
rcParams['axes.spines.left']   = False
rcParams['axes.spines.bottom'] = False
rcParams['figure.facecolor']   = C['bg']
rcParams['axes.facecolor']     = C['bg']
rcParams['text.color']         = C['ink']
rcParams['axes.labelcolor']    = C['ink']
rcParams['xtick.color']        = C['ink']
rcParams['ytick.color']        = C['ink']
rcParams['axes.grid']          = False
rcParams['savefig.dpi']        = 180


def load_and_prepare():
    df = pd.read_excel("dataset_nlp_age_gender.xlsx")
    sub_femmes = ['twoxchromosomes', 'askwomen']
    sub_hommes = ['askmen']

    mask_sub_f = df['subreddit_norm'].isin(sub_femmes)
    mask_sub_m = df['subreddit_norm'].isin(sub_hommes)

    #genre(extrait du flair

    subreddits_neutres = ~(mask_sub_f | mask_sub_m)

    mask_det_f = (df['genre_detected'] == 'F') & subreddits_neutres
    mask_det_m = (df['genre_detected'] == 'M') & subreddits_neutres

    femmes = df[mask_sub_f | mask_det_f].drop_duplicates()
    hommes = df[mask_sub_m | mask_det_m].drop_duplicates()

    print(f"Femmes : {len(femmes)} documents")
    print(f"  dont subreddit : {mask_sub_f.sum()}")
    print(f"  dont genre_detected (subreddits neutres) : {mask_det_f.sum()}")
    print(f"Hommes : {len(hommes)} documents")
    print(f"  dont subreddit : {mask_sub_m.sum()}")
    print(f"  dont genre_detected (subreddits neutres) : {mask_det_m.sum()}")

    return {'Femmes': femmes, 'Hommes': hommes}



# NORMALISATION
def get_weights(data_dict):
    """Ponderation inverse proportionnelle a la taille du sous-corpus."""
    total = sum(len(sub) for sub in data_dict.values())
    return {cat: (total / max(len(sub), 1)) for cat, sub in data_dict.items()}


def get_weighted_freq(df, weights, cat_name):
    """Frequence ponderee : occurrences brutes * coefficient de ponderation."""
    return {
        word: df['lemmas'].astype(str).str.contains(word, regex=False).sum()
               * weights[cat_name]
        for word in KEYWORDS
    }


def build_graph_normalized(df):
    """
    Graphe de co-occurrence normalise.
    poids = co_occurrences(w1, w2) / max(freq(w1), freq(w2))
    Seuil : weight > 0.02
    """
    freqs = {
        word: df['lemmas'].astype(str).str.contains(word, regex=False).sum()
        for word in KEYWORDS
    }
    co_occurrences = {
        (w1, w2): 0
        for i, w1 in enumerate(KEYWORDS)
        for w2 in KEYWORDS[i+1:]
    }
    for doc in df['lemmas'].astype(str):
        found = [w for w in KEYWORDS if w in doc]
        for i, w1 in enumerate(found):
            for w2 in found[i+1:]:
                pair = tuple(sorted((w1, w2)))
                co_occurrences[pair] += 1

    G = nx.Graph()
    for (w1, w2), count in co_occurrences.items():
        if count > 0 and max(freqs[w1], freqs[w2]) > 0:
            weight = count / max(freqs[w1], freqs[w2])
            if weight > 0.02:
                G.add_edge(w1, w2, weight=weight)
    return G


# ---------------------------------------------------------------------------
# VISUALISATION 1 : BARRES GROUPEES
# ---------------------------------------------------------------------------

def make_dashboard_bars(d, weights, title):
    freq_data = {
        name: get_weighted_freq(sub_df, weights, name)
        for name, sub_df in d.items()
    }

    x     = np.arange(len(KEYWORDS))
    width = 0.35

    COLOR_F = '#5B8DB8'   # bleu acier  — Femmes
    COLOR_M = '#C0714A'   # terre cuite — Hommes

    fig, ax = plt.subplots(figsize=(14, 5), facecolor=C['bg'])
    ax.set_facecolor(C['bg'])

    vals_f = [freq_data['Femmes'][k] for k in KEYWORDS]
    vals_m = [freq_data['Hommes'][k]  for k in KEYWORDS]
    y_max  = max(max(vals_f), max(vals_m))

    bars_f = ax.bar(x - width / 2, vals_f, width,
                    color=COLOR_F, label='Femmes', zorder=2)
    bars_m = ax.bar(x + width / 2, vals_m, width,
                    color=COLOR_M, label='Hommes',  zorder=2)

    for bar, v in zip(bars_f, vals_f):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + y_max * 0.012,
                    f'{v:.0f}', ha='center', va='bottom',
                    fontsize=7, color=C['ink'])

    for bar, v in zip(bars_m, vals_m):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + y_max * 0.012,
                    f'{v:.0f}', ha='center', va='bottom',
                    fontsize=7, color=C['ink'])

    ax.set_xticks(x)
    ax.set_xticklabels(KEYWORDS, rotation=45, ha='right', fontsize=9)
    ax.yaxis.grid(True, color=C['rule'], linewidth=0.6, zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.legend(fontsize=10, frameon=False)
    ax.set_title(title, fontsize=14, fontweight='bold',
                 color=C['ink'], pad=14)

    plt.tight_layout(pad=1.5)
    plt.savefig("BARS-GENRE.png", dpi=180, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("  OK  BARS-GENRE.png")


# ---------------------------------------------------------------------------
# VISUALISATION 2 : HEATMAP
# ---------------------------------------------------------------------------

def make_heatmap(d, weights, title):
    data = pd.DataFrame(
        [get_weighted_freq(sub, weights, name) for name, sub in d.items()],
        index=d.keys()
    )

    fig, ax = plt.subplots(figsize=(12, 2.8), facecolor=C['bg'])
    ax.set_facecolor(C['bg'])

    sns.heatmap(
        data,
        cmap='Blues',
        annot=True,
        fmt='.0f',
        linewidths=0.4,
        linecolor=C['bg'],
        ax=ax,
        cbar_kws={
            'label':  'frequence ponderee',
            'shrink': 0.7,
            'aspect': 20,
            'pad':    0.02,
        },
        annot_kws={'size': 8.5, 'color': C['ink']},
    )

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=8, color=C['mist'])
    cbar.outline.set_visible(False)
    cbar.ax.yaxis.label.set(fontsize=8, color=C['mist'])

    ax.set_title(title, fontsize=13, fontweight='bold',
                 color=C['ink'], pad=16, loc='left')
    ax.tick_params(axis='x', rotation=45, labelsize=8.5)
    ax.tick_params(axis='y', rotation=0,  labelsize=9)

    plt.tight_layout(pad=1.2)
    plt.savefig("HEATMAP-GENRE.png", dpi=180, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("  OK  HEATMAP-GENRE.png")


# ---------------------------------------------------------------------------
# VISUALISATION 3 : SNA
# ---------------------------------------------------------------------------

def make_dashboard_sna(d, title):
    n = len(d)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5.5),
                             facecolor=C['sna_bg'])
    if n == 1:
        axes = [axes]

    for i, (name, sub_df) in enumerate(d.items()):
        ax = axes[i]
        ax.set_facecolor(C['sna_bg'])
        G = build_graph_normalized(sub_df)

        if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
            ax.text(0.5, 0.5, "Aucune co-occurrence\nsignificative",
                    ha='center', va='center', fontsize=11,
                    color='white', transform=ax.transAxes)
            ax.set_title(name, fontsize=13, fontweight='bold',
                         color='white', pad=12)
            ax.axis('off')
            continue

        pos = nx.spring_layout(G, k=0.7, seed=42)
        degrees    = dict(G.degree())
        node_sizes = [500 + degrees.get(nd, 0) * 120 for nd in G.nodes()]

        edges       = list(G.edges(data=True))
        edge_widths = [e[2]['weight'] * 9 for e in edges]
        edge_alphas = [min(0.3 + e[2]['weight'] * 1.2, 0.85) for e in edges]

        for j, (u, v, data) in enumerate(edges):
            nx.draw_networkx_edges(
                G, pos, edgelist=[(u, v)], ax=ax,
                width=edge_widths[j],
                edge_color=[C['mist']],
                alpha=edge_alphas[j],
                style='solid'
            )

        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_size=[s + 120 for s in node_sizes],
            node_color='white', alpha=1
        )
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_size=node_sizes,
            node_color=C['slate'],
            edgecolors='white', linewidths=1.5
        )

        ax.set_xlim(ax.get_xlim())
        for node, (x, y) in pos.items():
            ns = node_sizes[list(G.nodes()).index(node)]
            offset_pts = -(np.sqrt(ns / np.pi) + 14)
            ax.annotate(
                node, xy=(x, y),
                xytext=(0, offset_pts),
                textcoords='offset points',
                ha='center', va='top',
                fontsize=7, fontweight='bold',
                color='white',
                bbox=dict(boxstyle='round,pad=0.15', fc=C['sna_bg'],
                          ec='none', alpha=0.75)
            )

        dens = nx.density(G)
        ax.set_title(name, fontsize=13, fontweight='bold',
                     color='white', pad=12)
        ax.text(0.5, -0.04,
                f"densit\u00e9  {dens:.2f}",
                transform=ax.transAxes, ha='center',
                fontsize=9, color=C['accent'], fontstyle='italic')
        ax.axis('off')

    fig.suptitle(title, fontsize=15, fontweight='bold',
                 color='white', y=1.03)
    plt.tight_layout(pad=1.5)
    plt.savefig("SNA-GENRE.png", dpi=180, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("  OK  SNA-GENRE.png")


# ---------------------------------------------------------------------------
# MOTEUR PRINCIPAL
# ---------------------------------------------------------------------------

def main():
    d = load_and_prepare()
    w = get_weights(d)

    print("\nGeneration des visuels...")
    make_heatmap(d, w,
                 "Intensit\u00e9 conceptuelle \u2014 Comparaison par genre")
    make_dashboard_bars(d, w,
                        "Fr\u00e9quences conceptuelles \u2014 Comparaison par genre")
    make_dashboard_sna(d,
                       "Structures relationnelles \u2014 Comparaison par genre")

    print("\nTermine. 3 fichiers generes :")
    print("  HEATMAP-GENRE.png")
    print("  BARS-GENRE.png")
    print("  SNA-GENRE.png")


if __name__ == "__main__":
    main()