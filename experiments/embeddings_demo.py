from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

sentence1 = "I forgot my password"
sentence2 = "I need to reset my password"
sentence3 = "My printer is not working"

embedding1 = model.encode(sentence1)
embedding2 = model.encode(sentence2)
embedding3 = model.encode(sentence3)

similarity_1_2 = cos_sim(embedding1, embedding2)
similarity_1_3 = cos_sim(embedding1, embedding3)

print()
print(f"'{sentence1}'")
print(f"'{sentence2}'")
print(f"Similarity: {similarity_1_2.item():.4f}")

print()
print(f"'{sentence1}'")
print(f"'{sentence3}'")
print(f"Similarity: {similarity_1_3.item():.4f}")
