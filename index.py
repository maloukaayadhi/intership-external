import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# --- Charger les données scrappées ---
with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# --- Préparer les passages ---
passages = []
for article in data:
    url = article["url"]
    for paragraph in article["content"]:
        passages.append({
            "text": paragraph,
            "url": url
        })

print(f"✅ {len(passages)} passages prêts pour l'index")

# --- Créer les embeddings ---
model = SentenceTransformer('all-MiniLM-L6-v2')  # léger et rapide
texts = [p["text"] for p in passages]
embeddings = model.encode(texts, convert_to_numpy=True)
print("✅ Embeddings générés")

# --- Créer l'index FAISS ---
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)  # index pour recherche vectorielle
index.add(embeddings)
print(f"✅ Index FAISS créé avec {index.ntotal} vecteurs")

# --- Sauvegarde de l'index (optionnel) ---
faiss.write_index(index, "rag_index.faiss")
with open("passages.json", "w", encoding="utf-8") as f:
    json.dump(passages, f, ensure_ascii=False, indent=4)

print("✅ Index et passages sauvegardés pour usage futur")
