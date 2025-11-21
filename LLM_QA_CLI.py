# LLM_QA_CLI.py
import os
import re
import sys
from groq import Groq
from dotenv import load_dotenv

load_dotenv()  # looks for .env file with GROQ_API_KEY=

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s\?\!\.]', ' ', text)  # remove punctuation except sentence ends
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_answer(question):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    prompt = f"""You are a helpful assistant. Answer the following question concisely and accurately.

Question: {question}

Answer:"""

    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama3-70b-8192",  # or "mixtral-8x7b-32768"
        temperature=0.5,
        max_tokens=1024
    )
    return chat_completion.choices[0].message.content.strip()

def main():
    print("=== LLM Question & Answer CLI (type 'exit' to quit) ===")
    while True:
        question = input("\nAsk your question: