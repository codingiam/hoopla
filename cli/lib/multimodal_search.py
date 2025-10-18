import os

from sentence_transformers import SentenceTransformer

from lib.search_utils import load_movies
from lib.semantic_search import cosine_similarity


class MultimodalSearch:
    def __init__(self, documents=[], model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents

    def embed_image(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        image_embedding = self.model.encode([image_path])
        return image_embedding[0]

    def image_search(self, image_path):
        image_embedding = self.embed_image(image_path)

        self.texts = []
        for doc in self.documents:#[:10]:
            self.texts.append(f"{doc['title']}: {doc['description']}")
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True) 

        similarities = []
        for i, text_embedding in enumerate(self.text_embeddings):
            similarity = cosine_similarity(image_embedding, text_embedding)
            similarities.append((similarity, i))

        similarities = sorted(similarities, key=lambda x: x[0], reverse=True)

        for i, pair in enumerate(similarities[:5], 1):
            similarity, idx = pair
            print(f"{i}. {self.documents[idx]["title"]} (similarity: {similarity:.3f})")
            print(f"   {self.documents[idx]["description"][:100]}")




def verify_image_embedding(image_path):
    searcher = MultimodalSearch()
    embedding = searcher.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")

def image_search_command(image_path):
    searcher = MultimodalSearch(load_movies())
    searcher.image_search(image_path)
