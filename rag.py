try:
    from sentence_transformers import SentenceTransformer
    import faiss
    MODELS_AVAILABLE = True
except ImportError:
    MODELS_AVAILABLE = False

import numpy as np

if MODELS_AVAILABLE:
    model = SentenceTransformer('all-MiniLM-L6-v2')
else:
    model = None

def load_knowledge():
    try:
        with open("data/career_data.txt", "r") as f:
            return f.readlines()
    except FileNotFoundError:
        return ["Career guidance data not found"]

def create_index(docs):
    if not MODELS_AVAILABLE:
        return None, None
    embeddings = model.encode(docs)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index, embeddings

def query_rag(query, docs, index):
    if not MODELS_AVAILABLE or model is None:
        # Fallback: simple keyword matching
        query_lower = query.lower()
        results = []
        for doc in docs:
            if any(word in doc.lower() for word in query_lower.split()):
                results.append(doc)
        return results[:3] if results else ["No matching information found"]
    
    q_embedding = model.encode([query])
    D, I = index.search(np.array(q_embedding), k=3)
    
    results = [docs[i] for i in I[0]]
    return results