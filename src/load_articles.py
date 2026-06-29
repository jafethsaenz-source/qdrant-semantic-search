import json
from sentence_transformers import SentenceTransformer
from qdrant_client.models import PointStruct

from config import client

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("data/articles.json", "r") as file:
	articles = json.load(file)

points = []

for article in articles:
	print(f"Creating embedding for: {article['title']}")

	embedding = model.encode(article["content"])

	points.append(
		PointStruct(
			id=article["id"],
			vector=embedding.tolist(),
			payload={
				"title": article["title"],
				"content": article["content"],
			}
		)
	)

client.upsert(
	collection_name="support_articles",
	points=points,
)

print(f"Uploaded {len(points)} articles!")
