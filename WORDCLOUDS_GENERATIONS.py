import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Chargement du corpus
df = pd.read_excel('dataset_nlp.xlsx')

# Mapping des générations
mapping_macro = {
    'GenZ': ['genz', 'teenagers', 'zillennials', 'oldergenz'], 
    'GenX': ['genx'], 
    'Millennials': ['millennials', 'adulting']
}

mapping_micro = {
    'Teenagers': ['teenagers'], 
    'OlderGenZ': ['oldergenz'], 
    'Zillennials': ['zillennials'],
    'Autres': ['genz', 'genx', 'millennials', 'adulting', 'relationships', 
               'amitheasshole', 'relationship_advice', 'raisedbynarcissists', 
               'askwomen', 'askmen', 'twoxchromosomes']
}

# Assignation des catégories
def get_gen(subreddit, mapping):
    for gen, subs in mapping.items():
        if subreddit in subs: return gen
    return None

df['macro_gen'] = df['subreddit_norm'].apply(lambda x: get_gen(x, mapping_macro))
df['micro_gen'] = df['subreddit_norm'].apply(lambda x: get_gen(x, mapping_micro))

# Fonction de génération des nuages de mots
def plot_wordclouds(df, column_name, title_prefix, exclude=None):
    unique_gens = [g for g in df[column_name].unique() if g is not None and g != exclude]
    
    valid_gens = []
    for gen in unique_gens:
        text = " ".join(df[df[column_name] == gen]['lemmas'].dropna())
        if len(text.strip()) > 0:
            valid_gens.append(gen)
    
    if not valid_gens: return

    fig, axes = plt.subplots(1, len(valid_gens), figsize=(20, 5))
    if len(valid_gens) == 1: axes = [axes]
    
    for i, gen in enumerate(valid_gens):
        text = " ".join(df[df[column_name] == gen]['lemmas'].dropna())
        wc = WordCloud(width=800, height=800, background_color='white', colormap='viridis').generate(text)
        axes[i].imshow(wc, interpolation='bilinear')
        axes[i].set_title(f"{title_prefix}: {gen}", fontsize=14, fontweight='bold')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()
print(df['macro_gen'].value_counts())
print(df['micro_gen'].value_counts())

# Génération des visuels
plot_wordclouds(df, 'macro_gen', "Macro-Génération")
plot_wordclouds(df, 'micro_gen', "Micro-Génération", exclude='Autres')