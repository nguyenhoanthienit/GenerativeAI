# 1. Use chunking to build a bot that answers questions about famous people's biographies, anime, etc.
#   - <https://en.wikipedia.org/wiki/S%C6%A1n_T%C3%B9ng_M-TP>
#   - <https://en.wikipedia.org/wiki/Jujutsu_Kaisen>
import chromadb
from chromadb.utils import embedding_functions
from wikipediaapi import Wikipedia
from openai import OpenAI
import os
from dotenv import load_dotenv

COLLECTION_NAME = "naruto"

client = chromadb.PersistentClient(path="./data")
client.heartbeat()

embedding_function = embedding_functions.DefaultEmbeddingFunction()

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_function
)

wiki = Wikipedia('nguyenhoanthienit/1 (nguyenhoanthienit@gmail.com)', 'en')
doc = wiki.page("Naruto").text

# print(doc)

paragraphs = doc.split('\n\n')

# save in collection
for index, paragraph in enumerate(paragraphs):
    collection.add(documents=[paragraph], ids=[str(index)])

# print(collection.peek())

questions = [
    "Why Naruto want to become Hokage?",
    "Why Sasuke want to kill Itachi?",
    "Why Naruto and Sasuke fight each other?",
]
query = " ".join(questions)  # used in the prompt later

# Each question is a separate element -> Chroma finds 3 paragraphs for each question
q = collection.query(query_texts=questions, n_results=3)

# q["documents"] = [[3 paragraphs for Q1], [3 paragraphs for Q2], [3 paragraphs for Q3]]
# Merge into a single list, removing duplicates (preserving order)
CONTEXT = []
for docs in q["documents"]:
    for d in docs:
        if d not in CONTEXT:
            CONTEXT.append(d)
# print(CONTEXT)

prompt = f"""
You are a helpful assistant that provides information about famous people, anime, and other topics based on the context provided. Use the context to answer the question accurately.
Context: {CONTEXT}
Question: {query}
"""

GROQ_API_KEY = os.getenv('GROQ_API_KEY')
client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

# rag response
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": prompt}],
    temperature=0
)

print(response.choices[0].message.content)