from vertexai.generative_models import GenerativeModel
from utils import authenticate
from config import REGION
import vertexai


def generate_answer(context, question):
    credentials, PROJECT_ID = authenticate()

    vertexai.init(project=PROJECT_ID, location=REGION, credentials=credentials)

    model = GenerativeModel("gemini-1.0-pro")

    prompt = f"""
    You are a StackOverflow expert.

    Context:
    {context}

    Question:
    {question}
    """

    response = model.generate_content(prompt)

    return response.text