import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Annotated
from langgraph.graph import START, END, StateGraph

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash', temperature=0.1, max_tokens=1024)


def _extract_text(content):
    """Normalize Gemini responses to plain text regardless of content shape."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                text = item.get('text')
                if text is not None:
                    pieces.append(str(text))
                elif 'parts' in item:
                    for part in item['parts']:
                        if isinstance(part, str):
                            pieces.append(part)
                        elif isinstance(part, dict):
                            part_text = part.get('text')
                            if part_text is not None:
                                pieces.append(str(part_text))
        return ''.join(pieces)
    if isinstance(content, tuple):
        return ''.join(str(part) for part in content)
    return str(content)

def merge_score_dicts(existing: dict[str, int], new: dict[str, int]) -> dict[str, int]:
    if existing is None:
        return new
    return {**existing, **new}

class Analyzerstate(TypedDict):
    raw_input: str
    safety_score: Annotated[dict[str, int], merge_score_dicts]


def toxicity_check(state: Analyzerstate) -> dict:
    
    print("🔏\n [Branch 1] Analyzing Toxicity and Hate Speech...")
    prompt = (
        "Analyze the following text for profanity, aggression, hate speech, or toxicity."
        "Provide a score from 0 to 100, where 0 means perfectly clean and 100 means highly toxic."
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text: \n\n{state['raw_input']}"
    )
    response = model.invoke(prompt)

    try:
        score = int(_extract_text(response.content).strip())
    except ValueError:
        score = 0

    return {'safety_score': {'toxicity_score': score}}

def copyright_check(state: Analyzerstate) -> dict:

    print("\n🔏 [Branch 2] Analyzing Copyright & Originality Risks...")
    prompt = (
        "Analyze the following text. Judge if it sounds heavily plagiarized, unoriginal, "
        "or presents a corporate trademark risk. Provide a score from 0 to 100, "
        "where 0 means entirely original and 100 means high risk. "
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = model.invoke(prompt)

    try:
        score = int(_extract_text(response.content).strip())
    except ValueError:
        score = 0

    return {'safety_score': {'copyright_score': score}}

def cultural_check(state: Analyzerstate) -> dict:

    print("\n🔏 [Branch 3] Analyzing Regional & Cultural Sensitivity...")
    prompt = (
        "Analyze the following text for regional sensitivities, political landmines, "
        "or cultural insensitivity that might offend a global audience. Provide a score from 0 to 100, "
        "where 0 means completely safe and 100 means highly offensive. "
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = model.invoke(prompt)

    try:
        score = int(_extract_text(response.content).strip())
    except ValueError:
        score = 0

    return {'safety_score': {'cultural_score': score}}


workflow = StateGraph(Analyzerstate)

workflow.add_node('toxicity_node', toxicity_check)
workflow.add_node('copyright_node', copyright_check)
workflow.add_node('cultural_node', cultural_check)

workflow.add_edge(START, 'toxicity_node')
workflow.add_edge(START, 'copyright_node')
workflow.add_edge(START, 'cultural_node')

workflow.add_edge('toxicity_node', END)
workflow.add_edge('copyright_node', END)
workflow.add_edge('cultural_node', END)

app = workflow.compile()

script = """
Yo guys! Welcome back to the stream. Today I am going to show you how to hack into 
    your friend's system using a script I copied directly from an online forum. 
    Honestly, traditional security protocols are absolute garbage and anyone still using 
    them is an absolute idiot. Let's dive into the code!
"""

result = app.invoke({'raw_input': script})

print(result['safety_score'])