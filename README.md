# LangGraph — Practical Workflows & AI Agent Patterns

A collection of practical **LangGraph implementations** exploring different patterns for building stateful, structured, and agentic LLM applications.

This repository was created as a hands-on exploration of **LangGraph, LangChain, RAG, tool calling, conditional routing, parallel execution, human-in-the-loop workflows, and iterative agent workflows**.

---

## 🚀 What This Repository Covers

The project demonstrates the following LangGraph concepts:

* Sequential workflows
* State management with `TypedDict`
* Conditional routing
* RAG pipelines
* Vector search with FAISS
* Parallel node execution
* Reducers
* Tool calling
* Web search
* Human-in-the-loop workflows
* Iterative agent loops
* Streamlit-based RAG application

---

## 📂 Project Structure

```text
LangGraph/
│
├── app.py
├── sequential_base.py
├── conditional_RAG.py
├── humanintheloop.py
├── iterative_tools.py
├── parallel_reducers.py
│
├── academics_handbook.pdf
├── fee_structure.pdf
│
├── requirements.txt
├── .gitignore
│
└── output/
```

---

# 📌 Scripts Explained

## 1. `sequential_base.py` — Sequential Workflow

This script demonstrates the **basic sequential workflow pattern in LangGraph**.

The workflow contains three LLM-powered nodes:

```text
START
  ↓
Editor
  ↓
Scriptwriter
  ↓
Translator
  ↓
END
```

### What happens?

**Step 1 — Editor**

The raw input text is sent to the LLM to:

* Fix grammar
* Correct spelling
* Improve flow
* Preserve the original meaning

The result is stored as `edited_text`.

**Step 2 — Scriptwriter**

The edited text is converted into an engaging video-script style.

The result is stored as `script_text`.

**Step 3 — Translator**

The generated script is converted into natural **Urdu + English**, keeping technical terms such as AI, LangGraph, and machine learning in English.

The final result is stored as `final_output`.

The script uses a `TypedDict` state containing:

```text
raw_input
edited_text
script_text
final_output
```

This is a straightforward example of how data moves from one LangGraph node to another.

---

# 2. `conditional_RAG.py` — Conditional RAG

This script demonstrates a **conditional RAG workflow** where the user's question is first classified before deciding whether retrieval is necessary.

The workflow is:

```text
                 ┌── Academic RAG ──┐
                 │                  │
START → Classifier               Response → END
                 │                  │
                 ├── Fee RAG ───────┤
                 │                  │
                 └── General ───────┘
```

### Step 1 — Build Knowledge Bases

Two PDFs are loaded:

* `academics_handbook.pdf`
* `fee_structure.pdf`

Each document is:

1. Loaded using `PyPDFLoader`
2. Split into chunks
3. Converted into embeddings using `all-MiniLM-L6-v2`
4. Stored in a FAISS vector store
5. Exposed through a retriever

The retrievers return the top 4 relevant chunks.

### Step 2 — Classify the Query

The LLM classifies the user's question into:

```text
academic
fee
general
```

For example:

```text
"What is the attendance requirement?"
        ↓
academic
```

or:

```text
"What is the tuition fee?"
        ↓
fee
```

or:

```text
"Hello, how are you?"
        ↓
general
```

### Step 3 — Conditional Routing

LangGraph routes the request based on the classification.

```text
academic → Academic Retriever
fee      → Fee Retriever
general  → No Retrieval
```

### Step 4 — Generate Response

For academic and fee questions, the retrieved PDF context is passed to the LLM.

For general questions, the LLM answers using its own knowledge.

This demonstrates how **conditional edges can dynamically choose different paths inside a LangGraph workflow**.

---

# 3. `humanintheloop.py` — Human-in-the-Loop

This script demonstrates how a **human can participate in an LLM workflow**.

The application generates a LinkedIn post and then pauses so that a human can review it.

The workflow is:

```text
START
  ↓
Writer
  ↓
Human Review
  ↓
 ┌───────────────┐
 │               │
Approved       Rejected
 │               │
 ↓               ↓
END           Writer
                 ↑
                 │
              Rewrite
```

### Writer

Gemini generates a professional LinkedIn post based on the provided topic.

The state keeps track of:

```text
topic
draft
review_feedback
is_approved
attempt
```

### Human Review

The `interrupt()` function pauses the graph and displays the generated draft.

The human can:

```text
approved
```

to accept it, or provide feedback such as:

```text
Make the introduction stronger.
```

The feedback is then stored in the graph state.

### Iteration

If the human rejects the post, the graph goes back to the writer.

The writer receives the previous feedback and generates an improved version.

The workflow allows a maximum of **3 attempts** before ending.

`MemorySaver` is used as the checkpointer so the workflow can resume after the interruption.

---

# 4. `iterative_tools.py` — Tool Calling + Iterative Agent

This script extends the human-review concept by giving the LLM access to a **web search tool**.

It uses:

* Gemini as the writer
* Mistral as the reviewer
* Tavily Search as the web-search tool

The workflow is:

```text
START
  ↓
Writer
  ↓
Does Writer Need Tool?
  ├── YES → Tavily Search
  │            ↓
  └────────→ Extract Draft
               ↓
            Reviewer
               ↓
        ┌──────┴──────┐
        ↓             ↓
     Approved       Rejected
        ↓             ↓
       END          Writer
```

### Writer

The writer generates a LinkedIn post.

If current information is required, it can call the Tavily search tool to retrieve fresh information.

### ToolNode

LangGraph's `ToolNode` executes the tool calls generated by the LLM.

The graph checks whether the writer produced tool calls:

```text
Tool call exists
      ↓
   ToolNode
```

Otherwise, it extracts the generated draft directly.

### Reviewer

Mistral evaluates the post against several criteria:

* Strong hook
* Clear takeaway
* Easy-to-read structure
* 150–200 words
* Engaging CTA/question
* Professional tone
* No hashtags

The reviewer returns either:

```text
APPROVED
```

or:

```text
REJECTED
```

with feedback.

### Iterative Loop

If rejected:

```text
Reviewer
   ↓
Feedback
   ↓
Writer
   ↓
Improved Draft
```

The process continues until the post is approved or **3 attempts** have been reached.

This script demonstrates a more **agentic workflow**, where the LLM can use tools and repeatedly improve its output.

---

# 5. `parallel_reducers.py` — Parallel Execution & Reducers

This script demonstrates one of the important LangGraph concepts: **running multiple nodes in parallel and combining their outputs using a reducer**.

The input text is analyzed from three different perspectives:

```text
                   ┌── Toxicity
                   │
START ─────────────┼── Copyright
                   │
                   └── Cultural Sensitivity
                           │
                           ↓
                         END
```

### Three Parallel Nodes

#### Toxicity Node

Analyzes:

* Profanity
* Aggression
* Hate speech
* Toxicity

and produces a score from 0–100.

#### Copyright Node

Analyzes:

* Originality
* Possible plagiarism
* Trademark/corporate risks

and produces a score.

#### Culture Node

Analyzes:

* Regional sensitivity
* Political issues
* Cultural insensitivity

and produces a score.

### Reducer

All three nodes update the same state key:

```text
safety_scores
```

The custom reducer:

```text
merge_score_dicts()
```

combines the individual dictionaries into one final dictionary.

For example:

```text
{
    "toxicity_level": 70,
    "copyright_risk": 40,
    "cultural_insensitivity": 20
}
```

This demonstrates how **reducers allow multiple parallel branches to safely contribute to the same piece of state**.

---

# 6. `app.py` — Streamlit College Assistant

`app.py` turns the RAG concept into a **user-facing Streamlit application**.

It provides a college assistant that can answer questions using:

* Academic handbook
* Fee structure
* General LLM knowledge

The application builds FAISS retrievers from the two PDF documents and caches the resources using Streamlit's `st.cache_resource`, so the knowledge base does not need to be rebuilt on every interaction.

### Query Flow

```text
User Question
      ↓
Query Classifier
      ↓
 ┌────┼────┐
 ↓    ↓    ↓
Academic Fee General
 ↓    ↓    ↓
Academic  Fee  No Retrieval
Retriever Retriever
 └────┼────┘
      ↓
   LLM Response
      ↓
    User
```

The user also selects their programme, allowing the response to be personalized for that student.

The application currently supports:

```text
BCA
BBA
B.Com (H)
```

The final answer is generated using Mistral.

---

# 🧠 LangGraph Concepts Demonstrated

| Script                 | Main Concept                            |
| ---------------------- | --------------------------------------- |
| `sequential_base.py`   | Sequential workflow                     |
| `conditional_RAG.py`   | Conditional routing + RAG               |
| `humanintheloop.py`    | Human-in-the-loop + interrupts          |
| `iterative_tools.py`   | Tool calling + iterative agent          |
| `parallel_reducers.py` | Parallel execution + reducers           |
| `app.py`               | Streamlit + Conditional RAG application |

---

# 🛠️ Technologies Used

* **Python**
* **LangGraph**
* **LangChain**
* **Mistral AI**
* **Google Gemini**
* **Hugging Face Embeddings**
* **FAISS**
* **Tavily Search**
* **Streamlit**
* **PyPDF**
* **python-dotenv**

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/tahirshamim/langGraph.git
cd langGraph
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file:

```env
MISTRAL_API_KEY=your_mistral_api_key
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

**Never commit API keys or `.env` files to GitHub.**

---

# ▶️ Running the Examples

Run individual LangGraph examples:

```bash
python sequential_base.py
```

```bash
python conditional_RAG.py
```

```bash
python humanintheloop.py
```

```bash
python iterative_tools.py
```

```bash
python parallel_reducers.py
```

Run the Streamlit application:

```bash
streamlit run app.py
```

---

# 🎯 Learning Goal

The main goal of this repository is to build a practical understanding of **LangGraph beyond simple LLM calls**.

The examples progress from basic workflows to more advanced agentic patterns:

```text
Sequential
    ↓
Conditional
    ↓
RAG
    ↓
Parallel + Reducers
    ↓
Human-in-the-Loop
    ↓
Tool Calling
    ↓
Iterative Agent Workflow
    ↓
Streamlit Application
```

This progression demonstrates how LangGraph can be used to construct **structured, stateful, conditional, parallel, tool-enabled, and human-supervised AI applications**.

---

## 👨‍💻 Author

**Tahir Shamim**

Computer Science Student | AI & Machine Learning Enthusiast

GitHub: https://github.com/tahirshamim

---

⭐ If you find this repository useful, consider giving it a star.
