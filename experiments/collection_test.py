from src.config import client
from qdrant_client.models import Distance, VectorParams

print("Connected to Qdrant!")

#client.create_collection(
#	collection_name="support_articles",
#	vectors_config=VectorParams(
#		size=384,
#		distance=Distance.COSINE,
#	),
#)

#print("Collection created successfully!")

collections = client.get_collections()
print(collections)
