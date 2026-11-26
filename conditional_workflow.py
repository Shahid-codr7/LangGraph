import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph.message import add_messages
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

model = ChatOpenAI(
    model="free-stack",  # Combo configured in OmniRoute
    api_key=os.environ["OMNIROUTE_API_KEY"],
    base_url=os.environ["OMNIROUTE_BASE_URL"],
    temperature=0.7,
)

embedding1 = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
embeddings2 = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embedding_model = embeddings2  # Choose the embedding model to use
# lAYER 0


# Building the general RAG retrievers
def build_retriever(pdf_path: str):

    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)

    chunks = splitter.split_documents(document)

    vectore_store = Chroma.from_documents(chunks, embedding_model)

    return vectore_store.as_retriever(search_kwargs={"k": 5})


class State(TypedDict):
    program: str
    message: Annotated[list, add_messages]
    query_type: str
    context: str


# lAYER 1
def classifier_node(state: State) -> dict:
    """Look at the latest user message and decide which path to take."""

    query = state["message"][-1].content
    prompt = (
        "Classify the following student query into exactly one category: "
        "'academic', 'fee', or 'general'.\n\n"
        "Use 'academic' for questions about attendance, exams, grading, credits, "
        "promotion, course structure, summer training, or degree requirements.\n"
        "Use 'fee' for questions about tuition, payment, refund, late charges, "
        "scholarships, or any money-related topic.\n"
        "Use 'general' for greetings, casual talk, or anything not related to "
        "the college rules or fee.\n\n"
        f"Query: {query}\n\n"
        "Return only one word: academic, fee, or general."
    )

    response = model.invoke(prompt)
    category = response.content.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "fee" in response:
        category = "fee"
    else:
        category = "general"

    return {"query_type": category}


def router_function(state: State) -> dict:
    """Routes the query to the appropriate node based on its type."""

    if state["query_type"] == "academic":
        return "academic_rag_node"
    elif state["query_type"] == "fee":
        return "fee_rag_node"
    else:
        return "general_node"


# lAYER 2


def academic_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the academics handbook."""

    academic_retriever = build_retriever("docs/academic.pdf")
    query = state["message"][-1].content

    docs = academic_retriever.invoke(query)

    context = "\n\n".join(doc.page_content for doc in docs)

    return {"context": context}


def fee_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the fees document."""

    fee_retriever = build_retriever("docs/fee.pdf")
    query = state["message"][-1].content

    docs = fee_retriever.invoke(query)

    context = "\n\n".join(doc.page_content for doc in docs)

    return {"context": context}


def general_node(state: State) -> dict:
    """Handles general queries that do not require RAG retrieval."""

    return {"context": "NO_CONTEXT"}


# lAYER 3


def response_node(state: State) -> dict:
    """Generates the final answer, personalized using the student's programme."""

    query = state["message"][-1].content
    program = state["program"]
    query_type = state["query_type"]
    context = state["context"]

    if query_type == "general":
        prompt = f"""
            You are a friendly academic assistant for a student studying {program}.
            Answer the student's question clearly and accurately:
            - Start with the direct answer, then briefly explain why.
            - Use a short example from {program} when it helps.
            - Use simple language and define technical terms.
            - If unsure or it depends on the university or syllabus, say so. Never invent facts or sources.
            - For homework-style questions, give hints and explanations unless the full solution is requested.
            - If the question is unrelated to {program}, answer it normally.
            - Keep it concise (under 200 words) unless asked for more.
            Question: {query}
            """

    else:
        prompt = f"""
            You are a friendly academic assistant for a student studying {program}.
            The student's question is a {type} query. Answer it using ONLY the context below.
            Context:
            {context}

            Rules:
            - Base every statement on the context. Do not add outside facts, numbers, dates, or links.
            - If the context only partly answers the question, answer that part and say what is missing.
            - If the context has nothing relevant, say: "I couldn't find this in the available information," and suggest who or where to check (e.g., the department or official website).
            - If the context contains conflicting details, point out the conflict instead of choosing one.
            - Tailor the answer to {program} where the context allows it.
            - Start with the direct answer, then give brief supporting details.
            - Use simple language, and keep it under 200 words unless asked for more.
            """

    response = model.invoke(prompt)
    return {"message": [("ai", response.content.strip())]}


graph = StateGraph(State)

graph.add_node("classifier", classifier_node)
graph.add_node("academic_rag_node", academic_rag_node)
graph.add_node("fee_rag_node", fee_rag_node)
graph.add_node("general_node", general_node)
graph.add_node("response", response_node)


graph.add_edge(START, "classifier")
graph.add_conditional_edges("classifier", router_function)
graph.add_edge("fee_rag_node", "response")
graph.add_edge("academic_rag_node", "response")
graph.add_edge("general_node", "response")
graph.add_edge("response", END)

app = graph.compile()


# RUN THE GRAPH
print("\n\nWELCOME TO THE COLLEGE ASSISTANT\n\n")
print("\n\nWHICH PROGRAMME ARE YOU IN?\n\n")

choice = input("Enter Option Number:\n1. BCA \n2. BBA \n3. B.com (H)\n 4. B.Tech\n")
query_input = input("Enter Your Question:\n")

programme = {"1": "BCA", "2": "BBA", "3": "B.Com", "4": "B.Tech"}

result = app.invoke(
    {"program": programme.get(choice, "B.Tech"), "message": query_input}
)
print("AI Response:", result["message"][-1].content.strip())
