"""
Streamlit chatbot 
Cara jalankan : streamlit run project_app.py
"""
import os
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pathlib import Path

env_path = Path(".env")

for line in env_path.read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip()

# Mengambil API Key
gemini_api_key = os.getenv("GEMINI_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")
# serpapi_key = os.getenv("SERPAPI_API_KEY")
client_gemini = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite")

#ChatBot
st.title("Multazam")
st.markdown("Multimodal User-centered Language Technology for Accessible Assistance and Management")

# nama = st.text_input(label="Nama ")
# st.markdown(body=f'Halo {nama} !')

# is_pressed = st.button(label = "Tekan untuk keluarin balon")
# if is_pressed:
#     st.balloons()
    
# https://docs.streamlit.io/develop/api-reference

## Chat input ##
#Buat chat history kalau belum ada
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = [
        SystemMessage(
            content  = """ You are an assistant specialized in answering questions about Hajj services in Indonesia.
                TONE:
                Friendly, respectful, patient, reassuring,
                and suitable for elderly users.

                Your main goal is to help older adults understand
                Hajj services in Indonesia easily, comfortably,
                and confidently."""
        )
    ]

#m menampilkan history chat 
for chat in st.session_state["chat_history"]:
    if type(chat) is SystemMessage:
        continue
    elif type(chat) is HumanMessage:
        role = "User"
    elif type(chat) is AIMessage:
        role = "AI"
    with st.chat_message(name = role):
        st.markdown(body = chat.text)
        
# minta prompt dari user  
user_prompt = st.chat_input(placeholder="Ask AI")
if not user_prompt:
    st.stop()
with st.chat_message(name = "User"):
    st.markdown(body = user_prompt)

st.session_state['chat_history'].append(HumanMessage(user_prompt))

#invoke response LLM
response = client_gemini.invoke(st.session_state["chat_history"])
st.session_state["chat_history"].append(response)

# tampilkan response AI
with st.chat_message(name = "AI"):
    st.markdown(body = response.text)
