import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import api_keys

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("user", "Question: {question}")
    ]
)

def get_llm(provider, model_name, api_key, temperature, max_tokens):
    if provider == "OpenAI":
        return ChatOpenAI(
            api_key=api_key,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    elif provider == "Groq":
        return ChatGroq(
            model=model_name,
            temperature=temperature,
        )

    elif provider == "Ollama":
        return OllamaLLM(
            model=model_name,
            temperature=temperature,
        )

def generate_response(question, llm):
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    return chain.invoke({"question": question})

st.title("Multi-LLM Q&A Chatbot")

# Sidebar
st.sidebar.title("Settings")

provider = st.sidebar.selectbox(
    "Select LLM Provider",
    ["OpenAI", "Groq", "Ollama"]
)

# Conditional API key input
api_key = None
if provider == "OpenAI":
    api_key = st.sidebar.text_input(
        "Enter OpenAI API Key",
        type="password"
    )

# Model selection per provider
if provider == "OpenAI":
    model = st.sidebar.selectbox(
        "Model",
        ["gpt-4o", "gpt-4o-mini", "gpt-4.1-mini"]
    )
elif provider == "Groq":
    model = st.sidebar.selectbox(
        "Model",
        ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    )
else:  # Ollama
    model = st.sidebar.selectbox(
        "Model",
        ["llama3", "gemma3:1b", "mistral"]
    )

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.3
)

max_tokens = 150
if provider != "Ollama":
    max_tokens = st.sidebar.slider(
    "Max Tokens",
    min_value=50,
    max_value=500,
    value=200
    )

st.write("Ask your question below:")
user_input = st.text_input("You:")

if user_input:
    if provider == "OpenAI" and not api_key:
        st.warning("Please enter your OpenAI API key.")
    else:
        llm = get_llm(
            provider=provider,
            model_name=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        response = generate_response(user_input, llm)
        st.write(response)