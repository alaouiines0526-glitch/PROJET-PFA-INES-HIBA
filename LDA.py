import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import json

# Gensim & LDAvis
from gensim import corpora, models
from gensim.models import CoherenceModel
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis

# NLTK Stopwords
import nltk
from nltk.corpus import stopwords

# Ignorer les avertissements de dépréciation/futurs de pyLDAvis et Gensim
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    nltk.data.find('corpora/stopwords')
except LookError:
    nltk.download('stopwords')

# ────────────────────────────────────────────────────────────────────────
# CONFIGURATION & RÈGLES DE PARTITIONNEMENT
# ────────────────────────────────────────────────────────────────────────
INPUT_FILE = 'dataset_nlp.xlsx'
OUTPUT_FILE = 'dataset_nlp_final_topics.xlsx'

STOPWORDS_LDA = set(stopwords.words('english'))
STOPWORDS_LDA.update({
    'like', 'just', 'get', 'got', 'know', 'think', 'want', 'would', 'could', 
    'really', 'people', 'feel', 'feeling', 'said', 'say', 'told', 'tell', 
    'make', 'time', 'thing', 'things', 'way', 'one', 'also', 'even', 'still', 
    'back', 'much', 'well', 'good', 'bad', 'right', 'wrong', 'new', 'need', 
    'going', 'went', 'come', 'came', 'year', 'years', 'day', 'days', 'lot',
    'reddit', 'post', 'edit', 'update', 'comment', 'deleted', 'removed', 'sub',
    'anyone', 'someone', 'something', 'anything', 'everyone', 'myself', 'himself',
    'herself', 'themselves', 'yourselves', 'ourselves'
})

# Fonctions d'assignation des axes démographiques
def assign_generation(row):
    age = row.get('age_detected', row.get('age', None))
    sub = str(row['subreddit_norm']).lower() if 'subreddit_norm' in row else ''
    
    if pd.notna(age) and isinstance(age, (int, float)):
        if age > 45: return 'GenX'
        elif 26 <= age <= 45: return 'Millennials'
        elif age == 25: return 'Zillennials'
        elif 20 <= age <= 24: return 'OlderGenZ'
        elif age <= 19: return 'Teenagers'
    
    if 'genx' in sub: return 'GenX'
    if 'millennials' in sub or 'adulting' in sub: return 'Millennials'
    if 'zillennials' in sub: return 'Zillennials'
    if 'oldergenz' in sub: return 'OlderGenZ'
    if 'teenagers' in sub: return 'Teenagers'
    if 'genz' in sub: return 'OlderGenZ'
    return None

def assign_genre(row):
    genre = str(row.get('genre_detected', row.get('gender', ''))).upper()
    if 'F' in genre or 'FEMME' in genre or 'WOMAN' in genre: return 'Féminin (F)'
    if 'M' in genre or 'HOMME' in genre or 'MAN' in genre: return 'Masculin (M)'
    
    sub = str(row['subreddit_norm']).lower() if 'subreddit_norm' in row else ''
    if sub in ['askwomen', 'twoxchromosomes']: return 'Féminin (F)'
    if sub in ['askmen', 'menshelp']: return 'Masculin (M)'
    return None

def clean_and_tokenize(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS_LDA and len(t) > 2]

# Encodage JSON customisé pour intercepter et corriger les types complexes NumPy
class CleanNumPyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.complex128, np.complex64)):
            return float(obj.real)  # Extraction de la composante réelle
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(CleanNumPyEncoder, self).default(obj)


# ────────────────────────────────────────────────────────────────────────
# FONCTION PRINCIPALE
# ────────────────────────────────────────────────────────────────────────
def main():
    print("=== Étape 1 : Chargement et application des règles de partitionnement ===")

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Le fichier {INPUT_FILE} est introuvable.")

    df = pd.read_excel(INPUT_FILE)

    if 'type' in df.columns:
        df = df[df['type'] == 'post'].copy()
        print(f" -> Filtrage des posts terminé. Taille du corpus : {len(df)} lignes.")

    if 'subreddit_norm' not in df.columns:
        df['subreddit_norm'] = df['subreddit'].str.lower() if 'subreddit' in df.columns else ''

    df['axe_generation'] = df.apply(assign_generation, axis=1)
    df['axe_genre'] = df.apply(assign_genre, axis=1)

    print(f" Répartition Générationnelle :\n{df['axe_generation'].value_counts(dropna=False)}")
    print(f" Répartition par Genre :\n{df['axe_genre'].value_counts(dropna=False)}")

    print("\n=== Étape 2 : Préparation des lemmes pour Gensim ===")
    col_texte = 'lemmas' if 'lemmas' in df.columns else 'content'
    df['tokens_lda'] = df[col_texte].apply(clean_and_tokenize)

    df = df[df['tokens_lda'].apply(len) > 0].copy()
    tokenized_texts = df['tokens_lda'].tolist()

    dictionary = corpora.Dictionary(tokenized_texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus_bow = [dictionary.doc2bow(text) for text in tokenized_texts]

    print("\n=== Étape 3 : Calcul des scores de cohérence (c_v) ===")
    k_range = range(4, 11)
    coherence_scores = []

    for k in k_range:
        test_model = models.LdaModel(
            corpus=corpus_bow, id2word=dictionary, num_topics=k,
            random_state=42, passes=8, alpha='auto'
        )
        cm = CoherenceModel(
            model=test_model, texts=tokenized_texts, dictionary=dictionary, coherence='c_v'
        )
        score = cm.get_coherence()
        coherence_scores.append((k, score))
        print(f"  -> Test K = {k:2d} | Score de cohérence c_v = {score:.4f}")

    best_k = max(coherence_scores, key=lambda x: x[1])[0]
    print(f" Graphe de cohérence calculé. Le K optimal mathématique est : {best_k}")

    plt.figure(figsize=(8, 4))
    plt.plot([x[0] for x in coherence_scores], [x[1] for x in coherence_scores], marker='o', color='#2C3E50', lw=2)
    plt.axvline(x=best_k, color='#E74C3C', linestyle='--', label=f'K optimal suggéré ({best_k})')
    plt.xlabel("Nombre de topics (K)")
    plt.ylabel("Score de Cohérence (c_v)")
    plt.title("Sélection du Nombre de Topics Analytiques")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.savefig('LDA_coherence_elbow.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n=== Étape 4 : Entraînement du modèle LDA final (K = {best_k}) ===")
    lda_final = models.LdaModel(
        corpus=corpus_bow, id2word=dictionary, num_topics=best_k,
        random_state=42, passes=25, alpha='auto', eta='auto', per_word_topics=True
    )

    print("\n--- Mots-clés initiaux par Topic ---")
    for idx, topic in lda_final.print_topics(num_words=8):
        print(f"Topic {idx} : {topic}")

    print("\n=== Étape 5 : Assignation du topic dominant à chaque document ===")
    def get_dominant_topic_details(bow):
        topics = lda_final.get_document_topics(bow)
        if not topics: return -1, 0.0
        dominant = max(topics, key=lambda x: x[1])
        return dominant[0], dominant[1]

    topics_info = [get_dominant_topic_details(b) for b in corpus_bow]
    df['dominant_topic'] = [t[0] for t in topics_info]
    df['topic_probability'] = [t[1] for t in topics_info]

    df_to_save = df.drop(columns=['tokens_lda'])
    df_to_save.to_excel(OUTPUT_FILE, index=False)
    print(f" Fichier enrichi avec les colonnes topics sauvegardé sous : {OUTPUT_FILE}")

    print("\n=== Étape 6 : Génération des visualisations croisées ===")
    topic_labels = []
    for i in range(best_k):
        words = [w for w, _ in lda_final.show_topic(i, topn=4)]
        topic_labels.append(f"T{i} : {', '.join(words)}")

    df_gen = df[df['axe_generation'].notna()]
    if len(df_gen) > 0:
        ct_gen = pd.crosstab(df_gen['axe_generation'], df_gen['dominant_topic'], normalize='index') * 100
        ordre_gen = [o for o in ['Teenagers', 'OlderGenZ', 'Zillennials', 'Millennials', 'GenX'] if o in ct_gen.index]
        ct_gen = ct_gen.reindex(ordre_gen)
        
        plt.figure(figsize=(10, 5))
        sns.heatmap(ct_gen, annot=True, fmt=".1f", cmap="Blues", xticklabels=topic_labels, cbar_kws={'label': '% de posts'})
        plt.title("Distribution des Thèmes Latents (LDA) par Cohorte Générationnelle", fontsize=12, fontweight='bold', pad=15)
        plt.ylabel("Cohortes Démographiques")
        plt.xlabel("Topics Découverts")
        plt.xticks(rotation=20, ha='right', fontsize=9)
        plt.tight_layout()
        plt.savefig('LDA_heatmap_generation.png', dpi=150)
        plt.close()
        print("  -> Heatmap Générationnelle sauvegardée : LDA_heatmap_generation.png")

    df_genre = df[df['axe_genre'].notna()]
    if len(df_genre) > 0:
        ct_genre = pd.crosstab(df_genre['axe_genre'], df_genre['dominant_topic'], normalize='index') * 100
        plt.figure(figsize=(10, 3))
        sns.heatmap(ct_genre, annot=True, fmt=".1f", cmap="Purples", xticklabels=topic_labels, cbar_kws={'label': '% de posts'})
        plt.title("Distribution des Thèmes Latents (LDA) par Genre", fontsize=12, fontweight='bold', pad=15)
        plt.ylabel("Genre")
        plt.xlabel("Topics Découverts")
        plt.xticks(rotation=20, ha='right', fontsize=9)
        plt.tight_layout()
        plt.savefig('LDA_heatmap_genre.png', dpi=150)
        plt.close()
        print("  -> Heatmap de Genre sauvegardée : LDA_heatmap_genre.png")

    print("\n=== Étape 7 : Génération de l'interface interactive pyLDAvis ===")
    vis_data = gensimvis.prepare(lda_final, corpus_bow, dictionary, sort_topics=False)
    
    # Surcharge de la méthode to_json pour injecter l'encodeur robuste CleanNumPyEncoder
    vis_data.to_json = lambda: json.dumps(vis_data.to_dict(), cls=CleanNumPyEncoder)

    pyLDAvis.save_html(vis_data, 'lda_visualisation_interactive.html')
    print(" Interface HTML générée avec succès : lda_visualisation_interactive.html")

    print("\n=== Traitement LDA Terminé avec succès ! ===")

if __name__ == '__main__':
    main()