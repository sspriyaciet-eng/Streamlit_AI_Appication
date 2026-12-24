
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# Step 1: Load API key
load_dotenv()

# Step 2: Initialize OpenAI model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7
)

# Step 3: Define the prompt
prompt = """
Act as a professional nutritionist.

Suggest exactly 5 healthy breakfast ideas.

Consider protein, fibre, balanced nutrition
and simple, affordable ingredients.

FORMAT:
1. Numbered list from 1 to 5.
2. One line for each idea.
3. No introduction or conclusion.
"""

# Step 4: Invoke the model
reply = llm.invoke(prompt)

# Step 5: Print only the response text
print(reply.content)
