import os
from typing import TypedDict

class pipelinestate(TypedDict):
    raw_input: str
    edited_text: str
    scripted_text: str
    final_output: str

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError(
        "Missing OPENROUTER_API_KEY. Add it to your .env file before running this script."
    )

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

model = ChatOpenAI(
    model=OPENROUTER_MODEL,
    openai_api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    temperature=0.8,
    max_tokens=1024,
    default_headers={
        "HTTP-Referer": "https://localhost",
        "X-Title": "LangGraph OpenRouter Example",
    },
)


def editor_node(state: pipelinestate) -> dict:
    """Stage 1: Cleans up grammar, removes typos, and refines the tone."""

    prompt = ("You are an expert copyeditor and linguistic assistant."
              "Your task is to clean up grammar, fix typos, eliminate awkward phrasing, and polish the tone of the provided text while strictly preserving its original meaning, voice, and intent." 
              "Do not add new information or change the core message." 
              "And Edit the following text and return only the final edited version, not any kind of explanation or additional text, just only the final script."
              f"Edit the following text: \n\n{state['raw_input']}")
    
    response = model.invoke(prompt)

    return {"edited_text": response.content.strip()}


def scriptwriter_node(state: pipelinestate) -> dict:
    """Stage 2: Writes a compelling script based on the edited text."""

    prompt = ("You are an expert scriptwriter."
              "Your task is to create a compelling and engaging script based on the provided edited text, ensuring it fits the desired format and tone." 
              "Do not add new information or change the core message." 
              "And Edit the following text and return only the final edited version, not any kind of explanation or additional text, just only the final script."
              f"Edit the following text: \n\n{state['edited_text']}")
    
    response = model.invoke(prompt)

    return {"scripted_text": response.content.strip()}


def translator_node(state: pipelinestate) -> dict:
    """Stage 3: Translates the script into another language."""

    prompt = ("You are an expert translator and linguistic assistant."
              "Your task is to translate the provided text into Hinglish while strictly preserving its original meaning, voice, and intent." 
              "Do not add new information or change the core message." 
              "And Edit the following text and return only the final edited version, not any kind of explanation or additional text, just only the final script."
              f"Edit the following text: \n\n{state['scripted_text']}")
    
    response = model.invoke(prompt)

    return {"final_output": response.content.strip()}


from langgraph.graph import StateGraph, START, END

graph = StateGraph(pipelinestate)

graph.add_node("editor", editor_node)
graph.add_node("script_writer", scriptwriter_node)
graph.add_node("translator", translator_node)

graph.add_edge(START, "editor")
graph.add_edge("editor", "script_writer")
graph.add_edge("script_writer", "translator")
graph.add_edge("translator", END)

app = graph.compile()


raw_script = """ 
AI Agents are becoming increasingly popular in the tech industry, and for good reason. These intelligent systems can perform a wide range of tasks, from automating repetitive processes to making complex decisions based on data analysis. As AI technology continues to advance, we can expect to see even more innovative applications of AI agents in various fields, including healthcare, finance, and customer service. The potential for AI agents to improve efficiency and productivity is immense, and businesses that embrace this technology are likely to gain a competitive edge in the market.
"""
try:
    result = app.invoke({"raw_input": raw_script})
except Exception as exc:
    raise RuntimeError(
        "OpenRouter model call failed. Check your OPENROUTER_API_KEY and ensure the selected model "
        f"'{OPENROUTER_MODEL}' is available on OpenRouter."
    ) from exc

print("\n--- Final Output ---")
print(result["final_output"])
