
import os
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

print("PROGRAM DIMULAI...")

# Membaca API Key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY tidak ditemukan!")

print("API KEY BERHASIL DIBACA")

# Tes model Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0
)

print("MENGHUBUNGI GEMINI...")

response = llm.invoke(
    "Jelaskan apa itu UMKM dalam 2 kalimat."
)

print("\nHASIL GEMINI:")
print(response.content)

# Tes embedding Gemini
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)

vector = embeddings.embed_query(
    "Cara mengelola keuangan UMKM"
)

print("\nHASIL EMBEDDING:")
print("Jumlah dimensi:", len(vector))
print("Status: Berhasil!")
