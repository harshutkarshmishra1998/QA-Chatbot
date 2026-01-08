import streamlit as st
import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import api_keys

# Prompt Template
prompt = ChatPromptTemplate(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("user", "Question:{question}")
    ]
)

def generate_response(question, api_key, llm, temperature, max_token):
    model = ChatOpenAI(
        api_key=api_key,
        model=llm,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    output_parser = StrOutputParser()
    chain = prompt|model|output_parser
    answer=chain.invoke({'question':question})
    return answer

# Streamlit WebApp
st.title("Q&A Chatbot")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your OpenAI API key", type="password")
llm = st.sidebar.selectbox("Select an OpenAI Model", ["gpt-4o", "gpt-4-turbo", "gpt-4"])
temperature = st.sidebar.slider("Temperature (How creative you want it to be?)", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens (How big you want the response?)", min_value=50, max_value=300, value=150)

st.write("Go ahead and ask any question")
user_input = st.text_input("You:")

if user_input:
    response=generate_response(user_input, api_key, llm, temperature, max_tokens)
    st.write(response)
else:
    st.write('Please provide the query')
