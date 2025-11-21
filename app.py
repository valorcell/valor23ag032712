# app.py
import streamlit as st
import os
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# Page config
st.set_page_config(page_title="LLM Q&A System", page_icon="🤖")
st.title("🤖 LLM Question & Answer System")
st.markdown("Powered by **Groq** + **Llama-3-70B**")

# Sidebar info
with st.sidebar:
    st.header("About")
    st.write("Simple Q&A system using Groq LLM API")
    st.write("Model: Llama-3-70b")
    st.caption("Made for Project 2 – NLP Q&A System")

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s\?\!\.]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@st.cache_data(show_spinner=False)
def get_llm_answer(question):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    prompt = f"""You are a helpful assistant. Answer concisely.

Question: {question}
Answer:"""
    
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama3-70b-8192",
        temperature=0.5,
        max_tokens=1024
    )
    return chat_completion.choices[0].message.content.strip()

# Main interface
question = st.text_area("Enter your question:", height=150, placeholder="e.g., What is the capital of France?")

if st.button("Get Answer", type="primary"):
    if question.strip():
        with st.spinner("Thinking..."):
            processed = preprocess(question)
            st.info(f"**Processed question:** {processed}")
            answer = get_llm_answer(processed)
            st.success("**Answer:**")
            st.markdown(answer)
    else:
        st.warning("Please enter a question!")

# Footer
st.markdown("---")
st.caption("Project 2 – NLP Question-and-Answering System | Built with Streamlit + Groq")