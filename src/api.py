MIN_SCORE = 0.35
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client.models import PointStruct
from qdrant_client.models import PointIdsList
from src.config import client
import uuid

app = FastAPI()

model = SentenceTransformer("all-MiniLM-L6-v2")

class Article(BaseModel):
    title: str
    content: str

@app.get("/")
def home():
    return {"message": "Semantic Search API is running"}

@app.post("/articles")
def add_article(article: Article):

    embedding = model.encode(article.content)
    
    article_uuid = str(uuid.uuid4())

    point = PointStruct(
        id=article_uuid,
        vector=embedding.tolist(),
        payload={
            "title": article.title,
            "content": article.content
        }
    )
    
    client.upsert(
        collection_name="support_articles",
        points=[point]
    )

    return {
        "message": "Article added successfully!",
        "id": article_uuid
    }

@app.get("/articles")
def get_articles():
    articles = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name="support_articles",
            limit=100,
            offset=offset
        )

        for point in points:
            articles.append({
                "id": point.id,
                "title": point.payload["title"],
                "content": point.payload["content"]
            })

        if offset is None:
            break

    return articles

@app.get("/search")
def search(q: str):
    query_vector = model.encode(q).tolist()

    results = client.query_points(
        collection_name="support_articles",
        query=query_vector,
        limit=3,
    )

    articles = []

    for point in results.points:
        if point.score >= MIN_SCORE:
            articles.append({
                "score": round(point.score, 4),
                "title": point.payload["title"],
                "content": point.payload["content"]
            })

    return articles

@app.delete("/articles/{article_id}")
def delete_article(article_id: str):
    client.delete(
        collection_name="support_articles",
        points_selector=PointIdsList(
            points=[article_id]
        )
    )

    return {
        "message": "Article deleted successfully!"
    }

@app.put("/articles/{article_id}")
def update_article(article_id: str, article: Article):

    points, _ = client.scroll(
        collection_name="support_articles",
        limit=100
    )

    article_exists = False

    for point in points:
        if str(point.id) == article_id:
            article_exists = True
            break

    if not article_exists:
        return {"error": "Article not found"}

    embedding = model.encode(article.content)

    point =  PointStruct(
        id=article_id,
        vector=embedding.tolist(),
        payload={
            "title": article.title,
            "content": article.content
        }
    )

    client.upsert(
        collection_name="support_articles",
        points=[point]
    )

    return {
        "message": "Article updated successfully",
        "id": article_id
    }
