import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
#CALCUL DES SCORES VADER
analyzer = SentimentIntensityAnalyzer()
df = pd.read_excel("dataset_nlp.xlsx") 

df['tokens'] = df['tokens'].astype(str)

print("Calcul des scores VADER sur la colonne tokens...")
df['vader_compound'] = df['tokens'].apply(lambda x: analyzer.polarity_scores(x)['compound'])

plt.style.use('dark_background')

# GRAPHIC 1 : GenX vs GenZ vs Millennials
print("Traitement du graphique Macro-Générations...")

mapping_macro = {
    'genx': 'GenX', 'millennials': 'Millennials',
    'genz': 'GenZ', 'teenagers': 'GenZ', 'oldergenz': 'GenZ'
}

df_macro = df[df['subreddit_norm'].isin(mapping_macro.keys())].copy()
df_macro['Macro_Generation'] = df_macro['subreddit_norm'].map(mapping_macro)

# Double Agrégation
sub_macro_means = df_macro.groupby('subreddit_norm').agg({
    'vader_compound': 'mean', 'Macro_Generation': 'first'
}).reset_index()
macro_final = sub_macro_means.groupby('Macro_Generation')['vader_compound'].mean().reset_index()
macro_final = macro_final.sort_values(by='vader_compound', ascending=True)

fig1, ax1 = plt.subplots(figsize=(9, 4.5), facecolor='#121212')
ax1.set_facecolor('#121212')
sns.barplot(x='vader_compound', y='Macro_Generation', data=macro_final, palette=["#7b2cbf", "#00b4d8", "#00f5d4"], edgecolor="none", width=0.5, ax=ax1)
ax1.xaxis.grid(True, linestyle=':', alpha=0.2, color='#ffffff', zorder=0)
ax1.set_axisbelow(True)
sns.despine(left=True, top=True, right=True, bottom=True)
ax1.set_title("Polarité Affective par Génération", fontsize=14, pad=25, weight='bold', color='#ffffff', loc='left')
ax1.set_xlabel("Score de Sentiment Moyen", fontsize=11, labelpad=12, color='#a0a0a0')
ax1.set_ylabel("")
ax1.tick_params(axis='y', labelsize=11, colors='#ffffff', length=0)
ax1.tick_params(axis='x', labelsize=10, colors='#a0a0a0')

for p in ax1.patches:
    width = p.get_width()
    if width > 0:
        ax1.text(width + 0.004, p.get_y() + p.get_height() / 2, f'{width:.3f}', va='center', ha='left', fontsize=11, weight='bold', color='#ffffff')

plt.tight_layout()
plt.savefig("vader_macro_dark.png", dpi=300, facecolor=fig1.get_facecolor(), bbox_inches='tight')
plt.close() 

print("Traitement du graphique Micro-Cohortes")

# GRAPHIC 2

mapping_micro = {
    'teenagers': 'Teenagers (13-19 ans)',
    'oldergenz': 'OlderGenZ (24-29 ans)',
    'zillennials': 'Zillennials (30-33 ans)'
}

df_micro = df[df['subreddit_norm'].isin(mapping_micro.keys())].copy()
df_micro['Micro_Cohort'] = df_micro['subreddit_norm'].map(mapping_micro)

# Double Agrégation 
sub_micro_means = df_micro.groupby('subreddit_norm').agg({
    'vader_compound': 'mean', 'Micro_Cohort': 'first'
}).reset_index()
micro_final = sub_micro_means.groupby('Micro_Cohort')['vader_compound'].mean().reset_index()
micro_final = micro_final.sort_values(by='vader_compound', ascending=True)


fig2, ax2 = plt.subplots(figsize=(9, 4.5), facecolor='#121212')
ax2.set_facecolor('#121212')

micro_colors = ["#ff0054", "#ff5400", "#ffbd00"] 

sns.barplot(x='vader_compound', y='Micro_Cohort', data=micro_final, palette=micro_colors, edgecolor="none", width=0.5, ax=ax2)
ax2.xaxis.grid(True, linestyle=':', alpha=0.2, color='#ffffff', zorder=0)
ax2.set_axisbelow(True)
sns.despine(left=True, top=True, right=True, bottom=True)
ax2.set_title("Focus : Polarité des Sous-Générations", fontsize=14, pad=25, weight='bold', color='#ffffff', loc='left')
ax2.set_xlabel("Score de Sentiment Moyen", fontsize=11, labelpad=12, color='#a0a0a0')
ax2.set_ylabel("")
ax2.tick_params(axis='y', labelsize=11, colors='#ffffff', length=0)
ax2.tick_params(axis='x', labelsize=10, colors='#a0a0a0')

for p in ax2.patches:
    width = p.get_width()
    if width > 0:
        ax2.text(width + 0.004, p.get_y() + p.get_height() / 2, f'{width:.3f}', va='center', ha='left', fontsize=11, weight='bold', color='#ffffff')

plt.tight_layout()
plt.savefig("vader_micro_dark.png", dpi=300, facecolor=fig2.get_facecolor(), bbox_inches='tight')
plt.close()

print(" deux graphiques ('vader_macro_dark.png' et 'vader_micro_dark.png') sont prêts.")