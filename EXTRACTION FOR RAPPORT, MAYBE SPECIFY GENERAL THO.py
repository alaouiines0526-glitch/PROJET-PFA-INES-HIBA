import requests
import json
import time
import csv
import os

SUBREDDITS = [ 'AskMen', 'AskWomen', 'GenX', 'GenZ', 'Millennials', 'teenagers',
    'OlderGenZ', 'Zillennials', 'amitheasshole','raisedbynarcissists','relationship_advice','relationships','twoxchromosomes'
]

KEYWORDS = [
    'boundaries', 'gaslight',  'gatekeeping', 
    'love bombing', 'projection', 'safe space', 'toxic', 'trauma', 
    'trigger'
]

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5'
}

OUTPUT_CSV = 'reddit_final_dataset_clean.csv'

COLONNES_FINALES = [
    'type', 'post_id', 'num_comment', 'subreddit', 'key word', 
    'author', 'title', 'content', 'author flair', 'created_utc', 'score', 'id', 'url'
]

if not os.path.exists(OUTPUT_CSV):
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLONNES_FINALES)
        writer.writeheader()

def save_row(data_row):
    with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLONNES_FINALES)
        writer.writerow(data_row)

def extract_reddit_data(subreddit, query, seen_items, limit=900):
    after = None
    posts_count = 0
    print(f"Extraction : r/{subreddit} -> '{query}'")

    while posts_count < limit:
        url = f"https://www.reddit.com/r/{subreddit}/search.json?q={query}&restrict_sr=1&sort=new&limit=100"
        if after:
            url += f"&after={after}"
        
        try:
            response = requests.get(url, headers=HEADERS, timeout=15)
            if response.status_code == 403:
                time.sleep(60)
                continue
            elif response.status_code == 429:
                time.sleep(30)
                continue
            elif response.status_code != 200:
                time.sleep(10)
                continue
            
            data = response.json()
            children = data['data']['children']
            if not children:
                break
            
            for post in children:
                p_data = post['data']
                post_id = p_data.get('id')
                
                if post_id not in seen_items:
                    seen_items.add(post_id)
                    
                    # Structure Post alignée
                    post_row = {
                        'type': 'post',
                        'post_id': post_id,
                        'num_comment': p_data.get('num_comments'),
                        'subreddit': subreddit,
                        'key word': query,
                        'author': p_data.get('author', '[deleted]'),
                        'title': p_data.get('title'),
                        'content': p_data.get('selftext', ''),
                        'author flair': p_data.get('author_flair_text'),
                        'created_utc': p_data.get('created_utc'),
                        'score': p_data.get('score'),
                        'id': post_id,
                        'url': p_data.get('url')
                    }
                    save_row(post_row)
                    posts_count += 1
                    
                    # Extraction des commentaires de la publication
                    comments_url = f"https://www.reddit.com{p_data.get('permalink')}.json"
                    try:
                        c_response = requests.get(comments_url, headers=HEADERS, timeout=10)
                        if c_response.status_code == 200:
                            c_data = c_response.json()
                            if len(c_data) > 1:
                                comments_list = c_data[1]['data']['children']
                                for comment in comments_list:
                                    if comment['kind'] == 't1':
                                        c_payload = comment['data']
                                        c_id = c_payload.get('id')
                                        
                                        if c_id not in seen_items:
                                            seen_items.add(c_id)
                                            
                                            # Structure Comment alignée avec cases vides adaptées
                                            comment_row = {
                                                'type': 'comment',
                                                'post_id': post_id,
                                                'num_comment': '', 
                                                'subreddit': subreddit,
                                                'key word': query,
                                                'author': c_payload.get('author', '[deleted]'),
                                                'title': '', 
                                                'content': c_payload.get('body', ''),
                                                'author flair': c_payload.get('author_flair_text'),
                                                'created_utc': c_payload.get('created_utc'),
                                                'score': c_payload.get('score'),
                                                'id': c_id,
                                                'url': f"https://reddit.com{c_payload.get('permalink')}"
                                            }
                                            save_row(comment_row)
                    except Exception:
                        pass
            
            after = data['data'].get('after')
            if not after:
                break
            time.sleep(3)
            
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            time.sleep(15)
            continue
        except Exception:
            break

seen_items = set()
for sub in SUBREDDITS:
    for word in KEYWORDS:
        extract_reddit_data(sub, word, seen_items, limit=900)
        time.sleep(5)