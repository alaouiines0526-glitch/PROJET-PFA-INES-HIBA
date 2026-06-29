import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams
import seaborn as sns

KEYWORDS = ['boundaries', 'gaslight','gatekeeping',
            'love bombing', 'projection', 'safe space', 'toxic', 'trauma',
            'trigger']

C = {
    'ink':      '#0D0D0D',   
    'slate':    '#1C2B3A',   
    'steel':    '#2E4057',   
    'mist':     '#E8A838',   
    'accent':   '#C0392B',   
    'bg':       '#FAFAFA',   
    'sna_bg':   '#2D3B2E',   
    'rule':     '#D5DCE4',   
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
    df = pd.read_excel("dataset_nlp.xlsx")
    return df[df["subreddit_norm"] != "general"].copy()

def get_weights(data_dict):
    total = sum(len(sub) for sub in data_dict.values())
    return {cat: (total / max(len(sub), 1)) for cat, sub in data_dict.items()}

def get_weighted_freq(df, weights, cat_name):
    return {word: df['lemmas'].astype(str).str.contains(word).sum() * weights[cat_name]
            for word in KEYWORDS}

def build_graph_normalized(df):
    freqs = {word: df['lemmas'].astype(str).str.contains(word).sum() for word in KEYWORDS}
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



def _section_rule(fig, y, label):
    """Ligne éditoriale fine + label en petites capitales."""
    fig.add_artist(plt.Line2D([0.04, 0.96], [y, y],
                              transform=fig.transFigure,
                              color=C['rule'], linewidth=0.8, zorder=0))
    fig.text(0.04, y + 0.008, label.upper(),
             fontsize=7, color=C['mist'], fontweight='bold',
             transform=fig.transFigure, va='bottom', ha='left')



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

       
        pos = nx.spring_layout(G, k=0.7, seed=42)

       
        degrees = dict(G.degree())
        node_sizes = [500 + degrees.get(n_, 0) * 120 for n_ in G.nodes()]

        edges      = list(G.edges(data=True))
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
        trans = ax.transData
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
        ax.text(0.5, -0.04, f"densité  {dens:.2f}",
                transform=ax.transAxes, ha='center',
                fontsize=9, color=C['accent'], fontstyle='italic')
        ax.axis('off')

    fig.suptitle(title, fontsize=15, fontweight='bold',
                 color='white', y=1.03)
    plt.tight_layout(pad=1.5)
    plt.show()


def make_heatmap(d, weights, title):
    data = pd.DataFrame(
        [get_weighted_freq(sub, weights, name) for name, sub in d.items()],
        index=d.keys()
    )
    fig, ax = plt.subplots(figsize=(12, 3.6), facecolor=C['bg'])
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
            'label': 'fréquence pondérée',
            'shrink': 0.7,
            'aspect': 20,
            'pad': 0.02,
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
    plt.show()


def make_dashboard_bars(d, weights, title):
    n = len(d)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.2),
                             sharey=True, facecolor=C['bg'])
    for i, (name, sub_df) in enumerate(d.items()):
        ax = axes[i]
        ax.set_facecolor(C['bg'])
        f = get_weighted_freq(sub_df, weights, name)
        vals = list(f.values())
        keys = list(f.keys())

   
        norm   = plt.Normalize(min(vals), max(vals) + 1)
        colors = plt.cm.Blues(norm(vals))
        colors = np.clip(colors + 0.05, 0, 1)   

        bars = ax.bar(keys, vals, color=colors, width=0.62, zorder=2)

       
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.015,
                    f'{v:.0f}',
                    ha='center', va='bottom',
                    fontsize=7, color=C['ink'])

      
        ax.yaxis.grid(True, color=C['rule'], linewidth=0.6, zorder=1)
        ax.set_axisbelow(True)

        ax.tick_params(axis='x', rotation=55, labelsize=8)
        ax.tick_params(axis='y', labelsize=8)
        ax.set_title(name, fontsize=12, fontweight='bold',
                     color=C['ink'], pad=10)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight='bold',
                 color=C['ink'], y=1.02)
    plt.tight_layout(pad=1.5)
    plt.show()


#  MOTEUR PRINCIPAL 
def main():
    df = load_and_prepare()
    groups = {
        "Comparaison des générations": {
            'GenZ':       df[df['subreddit_norm'] == 'genz'],
            'Millennials': df[df['subreddit_norm'] == 'millennials'],
            'GenX':       df[df['subreddit_norm'] == 'genx'],
        },
        "Analyse fine des sous-groupes": {
            'Teenagers':  df[df['subreddit_norm'] == 'teenagers'],
            'Zillennials': df[df['subreddit_norm'] == 'zillennials'],
            'OlderGenZ':  df[df['subreddit_norm'] == 'oldergenz'],
        },
    }
    for label, d in groups.items():
        w = get_weights(d)
        make_heatmap(d, w, f"Intensité conceptuelle — {label}")
        make_dashboard_bars(d, w, f"Fréquences conceptuelles — {label}")
        make_dashboard_sna(d, f"Structures relationnelles — {label}")

if __name__ == "__main__":
    main()