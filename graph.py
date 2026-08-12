import os
import time
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI

load_dotenv()

Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-2",
    api_key=os.environ["GEMINI_API_KEY"],
)
Settings.llm = GoogleGenAI(
    model="gemini-flash-lite-latest",
    api_key=os.environ["GEMINI_API_KEY"],
)
llm = ChatGoogleGenerativeAI(model="gemini-flash-lite-latest", api_key=os.environ["GEMINI_API_KEY"])


def invoke_with_retry(prompt: str, retries: int = 3, delay: int = 15):
    for attempt in range(retries):
        try:
            return llm.invoke(prompt)
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"Rate limited, waiting {delay}s before retry...")
            time.sleep(delay)


def get_text(response) -> str:
    if isinstance(response.content, str):
        return response.content
    return "".join(block.get("text", "") for block in response.content if isinstance(block, dict))


README_PATHS = [
    r"C:\Users\DELL\Documents\AI Engineering Projects\05 - Scheduled Content Digest Pipeline\README.md",
    r"C:\Users\DELL\Documents\AI Engineering Projects\08 - Recursive Document Chunker + LlamaIndex RAG\README.md",
]

documents = []
for path in README_PATHS:
    with open(path, encoding="utf-8") as f:
        documents.append(Document(text=f.read()))

parser = MarkdownNodeParser()
nodes = parser.get_nodes_from_documents(documents)
index = VectorStoreIndex(nodes)
query_engine = index.as_query_engine()

MAX_DEBATE_TURNS = 4


class State(TypedDict):
    question: str
    route: str
    answer: str
    debate_transcript: list[str]
    turn: int


def router_node(state: State) -> State:
    prompt = (
        "Classify this question as exactly one word, RETRIEVE or DEBATE.\n"
        "RETRIEVE = it's asking for a specific fact that would be documented somewhere.\n"
        "DEBATE = it's asking for an opinion, a tradeoff judgment, or 'should we have done X'.\n\n"
        f"Question: {state['question']}"
    )
    response = invoke_with_retry(prompt)
    route = "debate" if "DEBATE" in get_text(response).upper() else "retrieve"
    return {**state, "route": route}


def route_decision(state: State) -> str:
    return state["route"]


def retrieve_node(state: State) -> State:
    reframe_prompt = (
        "Rewrite this question as a direct content question, removing any reference to "
        "a specific document, project number, or 'what does X say' framing. "
        "Just ask for the actual information.\n\n"
        f"Question: {state['question']}\n\n"
        "Rewritten question (just the question, nothing else):"
    )
    reframed = get_text(invoke_with_retry(reframe_prompt)).strip()
    response = query_engine.query(reframed)
    return {**state, "answer": str(response)}


def debate_for_node(state: State) -> State:
    transcript = "\n".join(state["debate_transcript"])
    prompt = (
        f"You are arguing FOR the position in this question: {state['question']}\n"
        f"Debate so far:\n{transcript}\n\n"
        "Give your next argument in 2-3 sentences. Respond to the other side's last point if there is one."
    )
    response = invoke_with_retry(prompt)
    entry = f"FOR: {get_text(response)}"
    return {**state, "debate_transcript": state["debate_transcript"] + [entry], "turn": state["turn"] + 1}


def debate_against_node(state: State) -> State:
    transcript = "\n".join(state["debate_transcript"])
    prompt = (
        f"You are arguing AGAINST the position in this question: {state['question']}\n"
        f"Debate so far:\n{transcript}\n\n"
        "Give your next argument in 2-3 sentences. Respond to the other side's last point if there is one."
    )
    response = invoke_with_retry(prompt)
    entry = f"AGAINST: {get_text(response)}"
    return {**state, "debate_transcript": state["debate_transcript"] + [entry], "turn": state["turn"] + 1}


def debate_continue(state: State) -> str:
    return "continue" if state["turn"] < MAX_DEBATE_TURNS else "judge"


def judge_node(state: State) -> State:
    transcript = "\n".join(state["debate_transcript"])
    prompt = (
        f"Question: {state['question']}\n\nDebate transcript:\n{transcript}\n\n"
        "As judge, give a final decision in 2-3 sentences, weighing both sides."
    )
    response = invoke_with_retry(prompt)
    return {**state, "answer": get_text(response)}


graph = StateGraph(State)
graph.add_node("router", router_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("debate_for", debate_for_node)
graph.add_node("debate_against", debate_against_node)
graph.add_node("judge", judge_node)

graph.set_entry_point("router")
graph.add_conditional_edges("router", route_decision, {"retrieve": "retrieve", "debate": "debate_for"})
graph.add_edge("retrieve", END)
graph.add_edge("debate_for", "debate_against")
graph.add_conditional_edges("debate_against", debate_continue, {"continue": "debate_for", "judge": "judge"})
graph.add_edge("judge", END)

app = graph.compile()

if __name__ == "__main__":
    questions = [
        "What does Project 5's README say about the Ollama fallback?",
        "Should Project 5 have used Redis or an in-process cache?",
    ]
    for q in questions:
        print("=" * 60)
        print(f"Question: {q}")
        result = app.invoke({"question": q, "route": "", "answer": "", "debate_transcript": [], "turn": 0})
        print(f"Route taken: {result['route']}")
        if result["debate_transcript"]:
            print("Debate transcript:")
            for line in result["debate_transcript"]:
                print(f"  {line}")
        print(f"Final answer: {result['answer']}")
        print()