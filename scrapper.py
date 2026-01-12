import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import json

# --- Configuration ---
BASE_URL = "https://www.medianet.tn"
URLS = [
    "/fr/actualites",      # page principale des actualités
    "/fr/foodstart",       # exemple d'autre page
    "/fr/services",        # page des services
    "/fr/offres",          # page des offres
    "/fr/a-propos",        # page à propos
]

# Fichiers de sortie
TXT_FILE = "data.txt"
JSON_FILE = "data.json"

# --- Stockage du contenu ---
all_articles = []

print("🚀 Scraping minimal du site Medianet...")

for url in URLS:
    # Vérifier si le lien est absolu ou relatif
    full_url = url if url.startswith("http") else urljoin(BASE_URL, url)

    try:
        response = requests.get(full_url, timeout=5)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Extraire titres et paragraphes
        content = []
        for tag in soup.find_all(["h1", "h2", "p"]):
            text = tag.get_text(strip=True)
            if text:
                content.append(text)

        if content:
            all_articles.append({
                "url": full_url,
                "content": content
            })
            print(f"✅ Contenu extrait de : {full_url}")
        else:
            print(f"⚠️ Aucun contenu trouvé sur : {full_url}")

    except requests.exceptions.RequestException as e:
        print(f"❌ Erreur avec {full_url}: {e}")

# --- Sauvegarde en TXT ---
with open(TXT_FILE, "w", encoding="utf-8") as f:
    for article in all_articles:
        f.write(f"URL: {article['url']}\n")
        for line in article["content"]:
            f.write(line + "\n")
        f.write("\n" + "="*50 + "\n\n")

# --- Sauvegarde en JSON ---
with open(JSON_FILE, "w", encoding="utf-8") as f:
    json.dump(all_articles, f, ensure_ascii=False, indent=4)

print(f"✅ Scraping terminé. {len(all_articles)} articles sauvegardés dans {JSON_FILE} et {TXT_FILE}")
