# Movie suggestion with RAG + Gradio UI:
#   Rewrite:  LLM turns the user's request (any language) into an English search query
#   Retrieve: Weaviate finds related movies (near_text)
#   Augment:  put those movies into the prompt
#   Generate: an LLM (Groq) writes the suggestion
import os

import gradio as gr
import weaviate
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Groq is OpenAI-compatible, so we use the OpenAI SDK with Groq's base_url.
# (Weaviate 1.27's generative-openai module only accepts OpenAI model names,
# so the generation step is done here in Python instead of in Weaviate.)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise SystemExit("GROQ_API_KEY is missing. Add it to your .env file.")
LLM_MODEL = "openai/gpt-oss-120b"
llm_client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")

# Language of the generated text
OUTPUT_LANGUAGE = "English"

# Reuse the collection created by insert-data.py
COLLECTION_NAME = "MovieCollection"
RESULT_LIMIT = 5

# Connect to the Weaviate server (same as movie-suggestion-ui.py)
vector_db_client = weaviate.connect_to_local(
    host=os.getenv("WEAVIATE_HOST", "localhost"),
    port=int(os.getenv("WEAVIATE_PORT", "8090")),
    grpc_port=int(os.getenv("WEAVIATE_GRPC_PORT", "50051")),
)
print("DB is ready: {}".format(vector_db_client.is_ready()))
if not vector_db_client.collections.exists(COLLECTION_NAME):
    raise SystemExit(f"Collection {COLLECTION_NAME} not found. Run insert-data.py first.")
movies = vector_db_client.collections.get(COLLECTION_NAME)


def ask_llm(prompt):
    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def rewrite_query(user_request):
    # The embedding model (MiniLM) only understands English, so a non-English request
    # (e.g. Vietnamese for "horror and comedy movies") would retrieve unrelated movies. Let the LLM turn it
    # into a short English search query first, e.g. "horror comedy movie".
    prompt = (
        "Convert the following movie request into a short English search query "
        "for a movie database (genres, mood, topics, actors). "
        "Output only the query, nothing else.\n\n"
        f"Request: {user_request}"
    )
    return ask_llm(prompt)


def retrieve(search_query):
    # Retrieve: semantic search for the movies closest to the query
    response = movies.query.near_text(query=search_query, limit=RESULT_LIMIT)
    return [movie.properties for movie in response.objects]


def format_movie(movie):
    return (
        f"Title: {movie['title']}\n"
        f"Genres: {', '.join(movie.get('genres') or [])}\n"
        f"Cast: {', '.join(movie.get('cast') or [])}\n"
        f"Summary: {movie.get('extract') or 'N/A'}"
    )


def suggest_grouped(found, user_request):
    # One prompt for all retrieved movies -> a single combined answer
    # (same idea as `grouped_task` in Weaviate)
    context = "\n\n".join(format_movie(m) for m in found)
    prompt = (
        f"The user is looking for: '{user_request}'.\n"
        f"Here are the movies found in our database:\n\n{context}\n\n"
        f"Briefly introduce these movies and explain why each one fits the request. "
        f"If a movie does not fit, say so. Only use the information above. "
        f"Format the answer in Markdown. Answer in {OUTPUT_LANGUAGE}."
    )
    return ask_llm(prompt)


def suggest_single(found):
    # One prompt per movie -> a separate introduction for each one
    # (same idea as `single_prompt` in Weaviate)
    parts = []
    for movie in found:
        prompt = (
            f"Write a short introduction of the movie: {movie['title']}, "
            f"summary: {movie.get('extract') or 'N/A'}. Answer in {OUTPUT_LANGUAGE}."
        )
        parts.append(f"### {movie['title']}\n{ask_llm(prompt)}")
    return "\n\n".join(parts)


def suggest_movies(user_request, mode):
    user_request = (user_request or "").strip()
    if not user_request:
        return [], "Please describe the movie you want."

    search_query = rewrite_query(user_request)
    found = retrieve(search_query)
    if not found:
        return [], f"Search query: `{search_query}`\n\nNo movies found."

    if mode == MODE_SINGLE:
        suggestion = suggest_single(found)
    else:
        suggestion = suggest_grouped(found, user_request)

    # Posters for the gallery (skip movies without a thumbnail)
    posters = [(m["thumbnail"], m["title"]) for m in found if m.get("thumbnail")]
    return posters, f"**Search query:** `{search_query}`\n\n{suggestion}"


MODE_GROUPED = "One combined suggestion"
MODE_SINGLE = "One intro per movie"

with gr.Blocks(title="Movie Suggestion with RAG") as interface:
    gr.Markdown("# 🎬 Movie Suggestion\nDescribe the movie you want, in any language.")
    request = gr.Textbox(
        label="Your request",
        placeholder="e.g. What are some good horror comedy movies with a female lead?",
        lines=2,
    )
    mode = gr.Radio([MODE_GROUPED, MODE_SINGLE], value=MODE_GROUPED, label="Mode")
    submit = gr.Button("Suggest", variant="primary")
    gallery = gr.Gallery(label="Movies", show_label=False, columns=RESULT_LIMIT, object_fit="contain")
    answer = gr.Markdown()

    # Click the button or press Enter in the textbox
    submit.click(fn=suggest_movies, inputs=[request, mode], outputs=[gallery, answer])
    request.submit(fn=suggest_movies, inputs=[request, mode], outputs=[gallery, answer])

if __name__ == "__main__":
    try:
        # Port 7861 because 7860 is used by movie-suggestion-ui.py in Docker
        interface.queue().launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7861")))
    finally:
        vector_db_client.close()
