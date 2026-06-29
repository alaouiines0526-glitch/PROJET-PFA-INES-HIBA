import pandas as pd
import re
import emoji
import spacy
from nltk.corpus import stopwords
import nltk

# 1. TÉLÉCHARGEMENT DES RESSOURCES ET CHARGEMENT DU MOTEUR SPACY
nltk.download('stopwords')
# On charge le modele anglais en desactivant le parser et le NER pour accelerer le traitement
nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])

# 2. CHARGEMENT DES DONNÉES 
df = pd.read_excel('dataset_cleaned.xlsx')
print('Shape initiale du dataset :', df.shape)

# 3. CONSTITUTION DE LA LISTE DE STOPWORDS SUR-MESURE 
stop_words = set(stopwords.words('english'))

mots_proteges = {
    # Négations (pour la polarité et le sentiment)
    "no", "not", "nor", "n't", "never", "none", "neither",
    "i", "me", "my", "myself", "we", "us", "our", "ourselves",
    
    # Other-Focus (Altérité /Blâme d'autrui)
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "they", "them", "their", "theirs", "themselves",
    
    # Rationalisation thérapeutique
    "because", "why", "since"
}

# Retrait des mots protégés de la liste de suppression globale de NLTK
stop_words = stop_words - mots_proteges

# 4. FONCTION DE PRÉTRAITEMENT DU TEXTE (PIPELINE NLP ADVANCED)
def preprocess_text(text):
    if not isinstance(text, str) or text.strip() == '':
        return '', ''

    # a) Démojisation : Traduction textuelle des émojis (ex: 😢 -> :crying_face:)
    text = emoji.demojize(text, delimiters=(" :", ": "))

    # b) Normalisation de la casse
    text = text.lower()

    # c) Nettoyage Regex : Suppression des URLs (http, https, www)
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # d) Nettoyage Regex : Suppression des balises utilisateurs et subreddits Reddit
    text = re.sub(r'\b[ur]/\w+', '', text)

    # e) Préservation de la ponctuation sémantique 
    # On garde les lettres minuscules (a-z), les espaces (\s), les deux-points (:) pour les émojis,
    # et l'apostrophe (') pour éviter de casser les contractions anglaises (don't, can't).
    text = re.sub(r"[^a-z\s:_']", ' ', text)

    # f) Compression des espaces multiples
    text = re.sub(r'\s+', ' ', text).strip()

    if not text:
        return '', ''

    # g) Processus Linguistique avec SpaCy (Tokenisation + Lemmatisation)
    doc = nlp(text)

    tokens = []
    lemmas = []
    for token in doc:
        word = token.text.strip()
        if not word:
            continue
            
        # Filtrage adaptatif basé sur notre liste personnalisée
        if word in stop_words:
            continue
        # Exclusion des fragments isolés de moins de 2 caractères (sauf s'il s'agit du pronom "i")
        if len(word) < 2 and word != 'i':
            continue
        if token.is_space:
            continue

        # Extraction des deux formats cibles
        tokens.append(word)
        lemmas.append(token.lemma_)

    return ' '.join(tokens), ' '.join(lemmas)

print('Traitement linguistique en cours (cette opération peut prendre quelques minutes)...')
results = df['content'].apply(preprocess_text)

df['tokens'] = results.apply(lambda x: x[0])
df['lemmas'] = results.apply(lambda x: x[1])
before = len(df)
df = df[df['lemmas'].str.strip() != '']
print(f'Lignes vides après filtrage NLP supprimées : {before - len(df)}')

print("\nAperçu des transformations :")
print(df[['content', 'tokens', 'lemmas']].head(3))

df.to_excel('dataset_nlp.xlsx', index=False)
print('\nTraitement NLP finalisé. Fichier disponible sous le nom : dataset_nlp.xlsx')
print('Shape finale du corpus :', df.shape)