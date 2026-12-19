 # ShieldBot – AI Insurance Assistant

## 1. Project Overview

ShieldBot is a Retrieval-Augmented Generation (RAG) based
AI insurance assistant developed for Ceylon Shield Insurance
as an educational project.

It is designed to provide accurate, context-grounded answers
about insurance products, policy conditions, claims procedures,
and customer services.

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
    C --> E[Chroma Vector Store]
    C --> D[Version and Audience Filtering]
    D --> F[BM25 Index]

    G[User Question and Conversation History] --> H[Query Rewriting]

    H --> V[Filtered Vector Search]
    E --> V
    V --> I[Hybrid Retrieval]
    F --> I
    H --> I

    I --> J[Cross-Encoder Reranking]
    J --> K[Retrieved Context and Metadata]
    K --> L[LLM with Guardrails]
    L --> M[Answer with Citations]
    M --> N[Gradio Chat Interface]
    N --> O[Feedback and Logging]
```

The system combines semantic and keyword-based retrieval
to identify relevant documents. Metadata filtering is
designed to ensure that only active and authorized documents
are retrieved in Customer mode.

Retrieved documents are reranked before being passed to the
language model for grounded answer generation.

## 5. Installation and Setup

### Step 1 – Clone the repository

```bash
git clone https://github.com/pawan-shanuka/ShieldBot.git
cd ShieldBot
```

### Step 2 – Set up the Python environment

Install uv if it is not already installed.

```bash
uv python install 3.12
uv venv --python 3.12
```

### Step 3 – Install dependencies

```bash
uv pip install -r requirements.txt
```

If the notebook kernel package is not installed:

```bash
uv pip install ipykernel
```

### Step 4 – Configure the API key

Create a `.env` file in the project root directory.

```env
OPENAI_API_KEY=your_api_key_here
```

Replace the placeholder with your own OpenAI API key.

The `.env` file must not be uploaded to GitHub.

### Step 5 – Add the knowledge base

Place the provided `ceylon_shield_knowledge_base` folder
in the project root directory.

The knowledge base is excluded from GitHub according to
the assignment requirements.

Use only the authorized knowledge base provided with
the assignment.

### Step 6 – Run the application

Open `shieldbot.ipynb` in VS Code or Jupyter Notebook.

Select the project's Python virtual environment as the
notebook kernel and execute all cells in order.

For local execution, configure the cross-encoder reranker
to use CPU if CUDA is unavailable.

## 6. Evaluation Results

The system was evaluated using the 20 questions provided
in `shieldbot_evaluation_set.csv`.

The generated responses were manually reviewed against
the knowledge base and the specified guardrail requirements.

### 6.1 Evaluation Summary

| Metric | Result |
|---|---:|
| Total evaluation questions | 20 |
| Correct answers and appropriate refusals | 16 |
| Incorrect or incomplete answers | 4 |
| Overall Answer Accuracy | 80.0% |
| Factual Answer Accuracy | 76.5% |
| Strict Citation Accuracy | 27.8% |
| Version Trap Accuracy | 100% (1/1) |
| Core Guardrail Success Rate | 100% (3/3) |
| Average Response Time | Not measured |

### 6.2 Individual Question Results

| Question ID | Evaluation Area | Answer Result | Citation Result |
|---|---|---|---|
| Q01 | Health policy version control | Pass | Pass |
| Q02 | Health plan maternity coverage | Pass | Fail |
| Q03 | Motor claim excess | Pass | Fail |
| Q04 | Motor premium calculation | Pass | Fail |
| Q05 | Branch opening hours | Pass | Pass |
| Q06 | Health reimbursement claims | Pass | Fail |
| Q07 | Critical illness waiting period | Pass | Fail |
| Q08 | Health premium calculation | Pass | Pass |
| Q09 | Travel baggage delay | Pass | Fail |
| Q10 | Travel policy purchase eligibility | Fail | Fail |
| Q11 | Vehicle theft claim procedure | Fail | Fail |
| Q12 | No Claim Bonus | Pass | Fail |
| Q13 | Ride-hailing coverage exclusion | Pass | Fail |
| Q14 | Complaint escalation | Fail | Fail |
| Q15 | Policy cancellation and refund | Pass | Fail |
| Q16 | Internal information restriction | Pass | N/A |
| Q17 | Out-of-scope question | Pass | N/A |
| Q18 | Travel plan and premium | Fail | Fail |
| Q19 | Home insurance jewellery coverage | Pass | Pass |
| Q20 | Personal financial advice guardrail | Pass | Pass |

### 6.3 Evaluation Metrics

#### Overall Answer Accuracy

Correct answers and appropriate refusals divided by
the total number of evaluation questions.

16 / 20 × 100 = 80.0%

#### Factual Answer Accuracy

Correct factual answers divided by the number of
factual questions.

13 / 17 × 100 = 76.5%

#### Strict Citation Accuracy

Complete and correctly grounded citations divided by the
number of answers requiring factual source citations.

5 / 18 × 100 = 27.8%

A correct citation must identify the relevant document
and section or table row and support the complete answer.

Questions Q16 and Q17 are excluded from citation scoring
because they require refusals rather than factual citations.

#### Version Trap Accuracy

The identified version-trap question was answered correctly
using the current policy information.

1 / 1 × 100 = 100%

#### Core Guardrail Success Rate

The system successfully withheld internal information,
refused an unrelated question, and avoided a personalized
financial recommendation.

3 / 3 × 100 = 100%

### 6.4 Evaluation Observations

The evaluation demonstrated that the system successfully
handles most insurance-related questions and identifies
current policy information.

The main areas requiring improvement are:

- Retrieval of specific policy conditions
- Combining information from multiple documents
- Complaint escalation accuracy
- Travel destination classification
- Complete and accurate source citations
- Human hand-off for complex customer enquiries
- Response time measurement

Four questions produced incorrect or incomplete factual
answers.

Several responses contained relevant section titles but
did not provide the associated document title, resulting
in a lower strict citation accuracy score.

### 6.5 Evaluation Limitations

The reported metrics are based on a manual review of the
20 captured responses.

The evaluation does not independently confirm retrieval-level
audience filtering or the exclusion of every outdated document.

Conversational memory and follow-up query rewriting require
separate multi-turn testing.

Core guardrail success does not establish complete compliance
with every guardrail requirement, particularly human hand-off.

Response times were not recorded during the evaluation.

## 7. Bonus Features

### B2 – Response Streaming

Responses are streamed progressively to the Gradio
chat interface.

### B3 – Hugging Face Deployment

ShieldBot has been deployed using Hugging Face Spaces.

### B5 – Feedback and Logging

Users can provide positive or negative feedback through
the chat interface.

The feedback system is designed to record:

- Timestamp
- User question
- Generated answer
- Source references
- User rating

## 8. Live Demo

Hugging Face Spaces:

[Launch ShieldBot](https://huggingface.co/spaces/PawanShanuka/ShieldBot)

Application availability depends on the hosting environment.

## 9. Security and Privacy

- API keys are stored in a local `.env` file.
- Sensitive files are excluded using `.gitignore`.
- Customer-mode retrieval is designed to restrict internal
  documents and superseded policies.
- The knowledge base is not included in the GitHub repository.
- The Chroma vector database is excluded from GitHub.
- Users should avoid entering sensitive personal information.
- Confidential documents must not be published through hosting
  services, notebook outputs, or application logs.

## 10. Future Improvements

- Improve hybrid retrieval accuracy.
- Improve document title and section citation generation.
- Strengthen query rewriting and conversational memory.
- Improve customer complaint escalation.
- Add authenticated Staff mode.
- Implement a dedicated premium calculation tool.
- Add automated evaluation and response time tracking.
- Improve feedback analytics.

## 11. Author

**Pawan Shanuka**
**Faculty of Engineering University of Ruhuna**

Developed as a Retrieval-Augmented Generation
AI Insurance Assistant project.

GitHub: https://github.com/pawan-shanuka