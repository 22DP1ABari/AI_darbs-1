from huggingface_hub import InferenceClient
from openai import OpenAI

HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN"
OPENAI_TOKEN = "YOUR_OPENAI_TOKEN"

hf = InferenceClient(token=HF_TOKEN)
openai_client = OpenAI(api_key=OPENAI_TOKEN)

def summarize_text(text):
    model = "facebook/bart-large-cnn"
    response = hf.text_generation(model=model, prompt=f"Summarize this:\n{text}")
    return response

def generate_keywords(text, n=5):
    model = "mistralai/Mixtral-8x7B-Instruct-v0.1"
    response = hf.text_generation(model=model, prompt=f"Generate {n} descriptive keywords about this text:\n{text}")
    return response

def generate_questions(text):
    prompt = f"Create 3 multiple-choice test questions about this text, each with 4 options and the correct answer marked."
    result = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt + "\n\n" + text}]
    )
    return result.choices[0].message.content

with open("text.txt", "r", encoding="utf-8") as f:
    content = f.read()

print("Summarized text:\n", summarize_text(content))
print("\n Keywords:\n", generate_keywords(content))
print("\n Test questions:\n", generate_questions(content))
