from groq import Groq
import os
from dotenv import load_dotenv
load_dotenv()

def chat_groq():
    return Groq(api_key=os.getenv("GROQ_API_KEY"))

     