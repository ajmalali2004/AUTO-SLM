from langchain_ollama import ChatOllama


def create_ollama_chat(name = "gpt-oss:120b-cloud",temp = 0.3):
    return ChatOllama(model=name,temperature=temp)