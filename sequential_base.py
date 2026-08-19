import os
from typing import TypedDict

#  state 
class pipelinestate(TypedDict):
    raw_input: str
    edited_text: str
    script_text: str
    final_output: str


from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI

load_dotenv()

# llm = ChatGroq(
#     model="llama-3.3-70b-versatile",
#     temperature=0.7
# )
llm = ChatMistralAI(
    model="mistral-small-latest",
    temperature=0.7
)



def editor_node(state: pipelinestate) -> dict:
    """Stage 1: Cleans up grammar, removes typos, and refines the tone."""

    print("\n--- [Stage 1] Executing Editor Node ---")

    prompt = (
        "You are an expert copyeditor. Clean up the following raw text. "
        "Fix any grammatical errors, spelling mistakes, and smooth out the transition flow "
        "while keeping the core message intact. Return only the edited text.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = llm.invoke(prompt)

    return {"edited_text": response.content.strip()}


def scriptwriter_node(state: pipelinestate) -> dict:
    """Stage 2: Formats the clean text into an engaging video script style."""

    print("\n--- [Stage 2] Executing Scriptwriter Node ---")

    prompt = (
        "You are a charismatic YouTube content creator. Take this edited text and transform "
        "it into a highly engaging, punchy, conversational video script hook. Make it sound "
        "like a real person speaking passionately. Return only the script content.\n\n"
        f"Edited Text:\n{state['edited_text']}"
    )

    response = llm.invoke(prompt)

    return {"script_text": response.content.strip()}


def translator_node(state: pipelinestate) -> dict:
    """Stage 3: Converts the script into natural Urdu + English."""

    print("\n--- [Stage 3] Executing Urdu-English Translator Node ---")

    prompt = (
        "You are an expert Urdu-English content localizer. Take the following script "
        "and convert it into natural, fluent, and engaging Urdu mixed with English. "
        "Do not translate it word-for-word. Naturally alternate between Urdu and English "
        "the way a Pakistani tech content creator would normally speak. "
        "Keep technical terms like AI, technology, agents, LangGraph, machine learning, "
        "and other commonly used English terms in English. "
        "Use Urdu for the rest of the explanation. Keep the tone conversational, energetic, "
        "and easy to understand. Return only the final Urdu-English text.\n\n"
        f"Script:\n{state['script_text']}"
    )

    response = llm.invoke(prompt)

    return {"final_output": response.content.strip()}


# Create the graph
from langgraph.graph import StateGraph, START, END

graph = StateGraph(pipelinestate)

# Add nodes
graph.add_node("editor", editor_node)
graph.add_node("scriptwriter", scriptwriter_node)
graph.add_node("translator", translator_node)

# Add edges (sequential workflow)
graph.add_edge(START, "editor")
graph.add_edge("editor", "scriptwriter")
graph.add_edge("scriptwriter", "translator")
graph.add_edge("translator", END)

# Compile the graph
app = graph.compile()


# Run the graph
result = app.invoke({
    "raw_input": "Iran Vs USA, The world is watching as tensions rise between these two nations. In this video, we will explore the historical context, current events, and potential consequences of this conflict. Stay tuned for an in-depth analysis and expert opinions on what this means for global politics."
})


# Output
print("\nYour final result is:\n")
print(result["final_output"])