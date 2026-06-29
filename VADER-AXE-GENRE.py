import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('dark_background')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'grid.color': '#2A2A2A',
    'axes.edgecolor': '#444444'
})

PALETTE_GENRE = {'Femmes': '#00E5FF', 'Hommes': '#FF007F'}

print("Chargement optimisé du fichier Excel en cours...")
'
columns_to_keep = ['subreddit_norm', 'author', 'vader_compound']

df = pd.read_excel(
    'dataset_nlp_with_vader.xlsx', 
    usecols=columns_to_keep,
    engine='openpyxl'
)

print("Fichier chargé ! Lancement des calculs...")

df['subreddit_norm'] = df['subreddit_norm'].astype(str).str.strip().str.lower()
genre_dict = {
    'twoxchromosomes': 'Femmes',
    'askwomen': 'Femmes',
    'askmen': 'Hommes'
}
df['genre'] = df['subreddit_norm'].map(genre_dict)

df_user_agg = df.groupby(['genre', 'subreddit_norm', 'author'], as_index=False)['vader_compound'].mean()

#DOUBLE AGRÉGATION 
# Moyenne par utilisateur au sein de chaque sous-espace
df_user_agg = df.groupby(['genre', 'subreddit_norm', 'author'], as_index=False)['vader_compound'].mean()

#Moyenne par sous-communauté 
df_sub_agg = df_user_agg.groupby(['genre', 'subreddit_norm'], as_index=False)['vader_compound'].mean()

#Agrégation par Macro-Genre
df_macro = df_sub_agg.groupby('genre', as_index=False)['vader_compound'].mean()
df_macro = df_macro.sort_values(by='vader_compound', ascending=False)

print("\nSCORESNORMALISES")
print(df_macro.to_string(index=False))
print("------------------------------------------\n")

#GÉNÉRATION DU GRAPHIQUE MACRO

fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(
    data=df_macro, 
    x='genre', 
    y='vader_compound', 
    palette=PALETTE_GENRE,
    ax=ax,
    hue='genre',
    legend=False
)

ax.axhline(0.05, color='#00FF66', linestyle='--', alpha=0.6, label='Seuil Positif (>= 0.05)')
ax.axhline(-0.05, color='#FF3333', linestyle='--', alpha=0.6, label='Seuil Négatif (<= -0.05)')

for p in ax.patches:
    ax.annotate(f"{p.get_height():.3f}", 
                 (p.get_x() + p.get_width() / 2., p.get_height() + 0.005), 
                 ha='center', va='center', color='white', fontweight='bold', xytext=(0, 5), textcoords='offset points')

ax.set_title("Polarité affective moyenne (VADER Compound) par Genre\n(Double agrégation normalisée)", pad=15)
ax.set_xlabel("\nGenre du Corpus d'Origine")
ax.set_ylabel("Score VADER Compound Moyen\n")

ax.set_ylim(df_macro['vader_compound'].min() - 0.05, df_macro['vader_compound'].max() + 0.05)
ax.grid(axis='y', linestyle=':', alpha=0.3)
ax.legend(loc='lower left', frameon=True, facecolor='#111111', edgecolor='#444444')

plt.tight_layout()
plt.savefig('vader_genre_macro.png', dpi=300, facecolor='#121212')
plt.close()

print(" Graphique sauvegardé ")