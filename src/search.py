from sentence_transformers import SentenceTransformer
from config import client

model = SentenceTransformer("all-MiniLM-L6-v2")

MIN_SCORE = 0.40

print("Semantic Search Engine")
print("Type 'exit' to quit.\n")

while True:
	query = input("Ask a question: ")

	if query.lower() == "exit":
		print("Goodbye!")
		break

	query_vector = model.encode(query).tolist()

	results = client.query_points (
		collection_name="support_articles",
		query=query_vector,
		limit=3,
	)

	print()
	
	found = False
	
	for point in results.points:
		if point.score >= MIN_SCORE:

			found = True
		
			print(f"Score: {point.score:.4f}")
			print(f"Title: {point.payload['title']}")
			print(f"Content: {point.payload['content']}")
			print()

	if not found:
        	print("No relevant articles found.")

	print("-" * 50)
