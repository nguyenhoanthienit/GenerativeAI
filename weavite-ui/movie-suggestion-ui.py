# Search movies from Weaviate using semantic search
import os

import gradio as gr
import weaviate

# Connect to the Weaviate server (run via docker-compose).
# Defaults to localhost:8090 (Weaviate port exposed by docker-compose);
# inside Docker, docker-compose.yml sets WEAVIATE_HOST=weaviate, WEAVIATE_PORT=8080.
vector_db_client = weaviate.connect_to_local(
    host=os.getenv("WEAVIATE_HOST", "localhost"),
    port=int(os.getenv("WEAVIATE_PORT", "8090")),
    grpc_port=int(os.getenv("WEAVIATE_GRPC_PORT", "50051")),
)
print("DB is ready: {}".format(vector_db_client.is_ready()))

# Collection name
COLLECTION_NAME = "MovieCollection"
# Number of movies to show
RESULT_LIMIT = 30


def search_movie(query):
    # Semantic search - NEAR_TEXT
    movie_collection = vector_db_client.collections.get(COLLECTION_NAME)
    # Fetch extra results because some movies have no thumbnail and get skipped
    response = movie_collection.query.near_text(
        query=query, limit=RESULT_LIMIT + 15
    )

    # Return thumbnail and title of related movies
    results = []
    for movie in response.objects:
        # Some movies have no thumbnail -> skip them so the Gallery doesn't break
        if not movie.properties.get('thumbnail'):
            continue
        movie_tuple = (movie.properties['thumbnail'], movie.properties['title'])
        results.append(movie_tuple)
        if len(results) == RESULT_LIMIT:
            break
    print(results)
    return results


# Let the gallery grow with its content so only the browser scrollbar is used
CSS = """
#movie-gallery, #movie-gallery .grid-wrap {
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
}
"""

with gr.Blocks(title="Movie Search with Vector Database", fill_width=True, css=CSS) as interface:
    query = gr.Textbox(label="Search movies", placeholder="Title, cast, genre,...")
    search = gr.Button(value="Search")
    gallery = gr.Gallery(elem_id="movie-gallery", label="Movies", show_label=False, columns=5, object_fit="contain")

    # When the user clicks Search, call search_movie with the query and show results in the gallery
    search.click(fn=search_movie, inputs=query, outputs=gallery)

# server_name="0.0.0.0" so Gradio is reachable from outside the container
interface.queue().launch(server_name="0.0.0.0", server_port=7860)
