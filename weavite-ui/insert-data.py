# Insert movie data into Weaviate
import json
import os
import urllib.request

import weaviate
from weaviate.classes.config import Configure, DataType, Property

DATA_URL = "https://assets.hoccodeai.com/extra/extra-data/movies-2020s.json"
COLLECTION_NAME = "MovieCollection"

# Connect to the Weaviate server (same as book.py)
vector_db_client = weaviate.connect_to_local(
    host=os.getenv("WEAVIATE_HOST", "localhost"),
    port=int(os.getenv("WEAVIATE_PORT", "8090")),
    grpc_port=int(os.getenv("WEAVIATE_GRPC_PORT", "50051")),
)
print("DB is ready: {}".format(vector_db_client.is_ready()))


def load_movies():
    print(f"Downloading data from {DATA_URL} ...")
    # The server rejects Python's default User-Agent (403), so send a custom one
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


def create_collection():
    # Drop the old collection (if any) so re-running the script doesn't duplicate data
    if vector_db_client.collections.exists(COLLECTION_NAME):
        print(f"Deleting existing collection: {COLLECTION_NAME}")
        vector_db_client.collections.delete(COLLECTION_NAME)

    return vector_db_client.collections.create(
        name=COLLECTION_NAME,
        # Use the embedding model running in the t2v-transformers container
        vectorizer_config=Configure.Vectorizer.text2vec_transformers(),
        properties=[
            Property(name="title", data_type=DataType.TEXT),
            Property(name="cast", data_type=DataType.TEXT_ARRAY),
            Property(name="genres", data_type=DataType.TEXT_ARRAY),
            Property(name="extract", data_type=DataType.TEXT),
            # Links carry no semantic meaning -> exclude them from the vector
            Property(name="href", data_type=DataType.TEXT, skip_vectorization=True),
            Property(name="thumbnail", data_type=DataType.TEXT, skip_vectorization=True),
        ],
    )


def insert_movies(collection, movies):
    with collection.batch.dynamic() as batch:
        for movie in movies:
            batch.add_object(properties={
                "title": movie.get("title", ""),
                "cast": movie.get("cast", []),
                "genres": movie.get("genres", []),
                "extract": movie.get("extract", ""),
                "href": movie.get("href", ""),
                "thumbnail": movie.get("thumbnail", ""),
            })

    failed = collection.batch.failed_objects
    if failed:
        print(f"{len(failed)} objects failed, e.g.: {failed[0].message}")


if __name__ == "__main__":
    try:
        movies = load_movies()
        print(f"Downloaded {len(movies)} movies")

        collection = create_collection()
        insert_movies(collection, movies)

        total = collection.aggregate.over_all(total_count=True).total_count
        print(f"Insert completed. Total movies in DB: {total}")
    finally:
        vector_db_client.close()
