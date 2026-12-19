# ShieldBot – AI Insurance Assistant

## 1. Project Overview

ShieldBot is a Retrieval-Augmented Generation (RAG) based
AI insurance assistant developed for Ceylon Shield Insurance.

It provides accurate, context-grounded answers about insurance
products, policy conditions, claims procedures, and customer services.

## 2. Key Features

- Smart document ingestion with YAML metadata extraction
- Structure-aware Markdown chunking
- Policy version control
- Customer audience filtering
- Hybrid retrieval using BM25 and vector search
- Cross-encoder reranking
- Query rewriting and conversational memory
- Grounded answers with source citations
- Insurance-specific guardrails
- Gradio chat interface
- Real-time response streaming
- User feedback and logging

## 3. Technologies Used

- Python 3.12
- OpenAI API
- LangChain
- ChromaDB
- BM25
- Sentence Transformers
- Gradio
- Hugging Face Spaces
- Python Frontmatter
- uv

## 4. System Architecture

```mermaid
flowchart TD
    A[Markdown Knowledge Base] --> B[YAML Metadata Extraction]
    B --> C[Structure-aware Chunking]
    C --> D[Version and Audience Filtering]
    D --> E[Chroma Vector Store]
    D --> F[BM25 Index]

    G[User Question] --> H[Query Rewriting and Memory]
    H --> I[Hybrid Retrieval]
    E --> I
    F --> I

    I --> J[Cross-Encoder Reranking]
    J --> K[Retrieved Context and Metadata]
    K --> L[LLM with Guardrails]
    L --> M[Answer with Citations]
    M --> N[Gradio Chat Interface]
    N --> O[Feedback and Logging]
```

## 5. Installation and Setup

### Step 1 – Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd shieldbot
```

### Step 2 – Set up the Python environment

```bash
uv python install 3.12
uv python pin 3.12
uv sync
```

### Step 3 – Install dependencies

```bash
uv pip install -r requirements.txt
```

### Step 4 – Configure the API key

Create a `.env` file in the project root directory.

```env
OPENAI_API_KEY=your_api_key_here
```

### Step 5 – Add the knowledge base

Place the provided `ceylon_shield_knowledge_base` folder
in the project root directory.

The knowledge base is excluded from GitHub according to
the assignment requirements.

### Step 6 – Run the application

Open `shieldbot.ipynb` and execute all cells using the
project's Python virtual environment.

For local execution, configure the reranker to use CPU
if CUDA is unavailable.

## 6. Evaluation Results

The system is evaluated using the 20 questions provided
in `shieldbot_evaluation_set.csv`.

| Metric | Result |
|---|---|
| Total evaluation questions | 20 |
| Answer Accuracy | Pending |
| Citation Accuracy | Pending |
| Version Control Accuracy | Pending |
| Guardrail Success Rate | Pending |
| Average Response Time | Pending |

## 7. Bonus Features

- Real-time response streaming
- Hugging Face Spaces deployment
- Positive and negative feedback logging

## 8. Live Demo

Hugging Face Spaces:

https://huggingface.co/spaces/PawanShanuka/ShieldBot

## 9. Security and Privacy

- API keys are stored in a local `.env` file.
- Sensitive files are excluded using `.gitignore`.
- Internal documents are restricted in Customer mode.
- The knowledge base and vector database are not
  included in the GitHub repository.

## 10. Author

Developed as a Retrieval-Augmented Generation
insurance assistant project.