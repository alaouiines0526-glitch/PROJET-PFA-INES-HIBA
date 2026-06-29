import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# 1. Chargement et pre-traitement
df = pd.read_excel('dataset_nlp.xlsx')

# Mapping des genres
mapping_genre = {
    'Femme': ['twoxchromosomes', 'askwomen'], 
    'Homme': ['askmen']
}

def get_genre(subreddit):
    for genre, subs in mapping_genre.items():
        if subreddit in subs: return genre
    return None

df['genre'] = df['subreddit_norm'].apply(get_genre)

# 2. Normalisation par sous-echantillonnage (Downsampling)
# On isole les donnees definies et on equilibre les groupes
df_genree = df[df['genre'].isin(['Homme', 'Femme'])]
n_min = df_genree['genre'].value_counts().min()

df_balanced = pd.concat([
    df_genree[df_genree['genre'] == 'Homme'].sample(n_min, random_state=42),
    df_genree[df_genree['genre'] == 'Femme'].sample(n_min, random_state=42)
])

# 3. Fonction de visualisation dediee au genre
def plot_gender_wordclouds(df_balanced):
    genres = ['Homme', 'Femme']
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    for i, genre in enumerate(genres):
        text = " ".join(df_balanced[df_balanced['genre'] == genre]['lemmas'].dropna())
        wc = WordCloud(width=800, height=800, background_color='white', colormap='viridis').generate(text)
        axes[i].imshow(wc, interpolation='bilinear')
        axes[i].set_title(f"Nuage de mots : {genre} (Normalise)", fontsize=16, fontweight='bold')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

# Execution
plot_gender_wordclouds(df_balanced)