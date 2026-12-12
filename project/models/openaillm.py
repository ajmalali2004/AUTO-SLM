from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

def chat_openai():
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))