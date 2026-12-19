# ShieldBot – AI Insurance Assistant

## 1. Project Overview

ShieldBot is a Retrieval-Augmented Generation (RAG) based
AI insurance assistant developed for the fictional
Ceylon Shield Insurance company as an educational project.

The system is designed to provide accurate, reliable,
and context-grounded answers related to insurance products,
policy conditions, premium rates, claims procedures,
and customer services.

ShieldBot combines hybrid retrieval, metadata filtering,
cross-encoder reranking, conversational memory, and
large language models to improve response accuracy
and relevance.

The application provides an interactive Gradio chat
interface with response streaming, source citations,
and user feedback functionality.

## 2. Key Features

- Smart document ingestion
- YAML front matter metadata extraction
- Structure-aware Markdown chunking
- Markdown table preservation
- Policy version control
- Customer audience filtering
- Hybrid retrieval using BM25 and semantic search
- Cross-encoder reranking
- Query rewriting and conversational memory
- Grounded answers with source citations
- Insurance-specific guardrails
- Interactive Gradio chat interface
- Real-time response streaming
- Positive and negative feedback buttons
- CSV-based feedback logging
- Hugging Face Spaces deployment

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Primary programming language |
| OpenAI API | Large language model and embeddings |
| LangChain | RAG pipeline development |
| ChromaDB | Vector database and semantic retrieval |
| BM25 | Keyword-based retrieval |
| Sentence Transformers | Cross-encoder reranking |
| Python Frontmatter | YAML metadata extraction |
| Gradio | Interactive chat interface |
| Hugging Face Spaces | Application deployment |
| python-dotenv | Environment variable management |
| CSV | Feedback storage |
| uv | Python environment and dependency management |

## 4. System Architecture

```mermaid
flowchart TD
    A[Markdown Knowledge Base] --> B[Document Ingestion]
    B --> C[YAML Metadata Extraction]
    C --> D[Structure-aware Chunking]

    D --> E[OpenAI Embeddings]
    E --> F[Chroma Vector Store]

    D --> G[Version and Audience Filtering]
    G --> H[BM25 Index]

    I[User Question] --> J[Query Rewriting and Memory]

    J --> K[Filtered Vector Retrieval]
    J --> L[BM25 Keyword Retrieval]

    F --> K
    H --> L

    K --> M[Hybrid Retrieval]
    L --> M

    M --> N[Cross-Encoder Reranking]
    N --> O[Relevant Context and Metadata]

    O --> P[LLM with Guardrails]
    P --> Q[Grounded Answer with Citations]
    Q --> R[Response Streaming]
    R --> S[Gradio Chat Interface]

    S --> T[Like or Dislike]
    T --> U[Feedback Logging]
    U --> V[Feedback CSV File]
```

### Architecture Description

1. Markdown documents are loaded from the knowledge base.

2. YAML front matter is extracted and stored as
   document metadata.

3. Documents are divided into structure-aware chunks
   based on Markdown headings and sections.

4. Policy status and audience metadata are used
   to restrict document retrieval.

5. OpenAI embeddings are generated and stored in ChromaDB.

6. BM25 keyword retrieval is combined with vector-based
   semantic retrieval.

7. Cross-encoder reranking identifies the most relevant
   retrieved document chunks.

8. The selected documents and their metadata are
   passed to the language model.

9. The language model generates grounded responses
   with source citations while following guardrails.

10. Responses are streamed through the Gradio chat interface.

11. Users can rate individual responses using feedback buttons.

12. Feedback is recorded in a CSV file for future analysis.

## 5. Project Structure

```text
ShieldBot/
├── shieldbot.ipynb
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The following files and directories are maintained locally
and excluded from the public GitHub repository:

```text
.env
.venv/
ceylon_shield_knowledge_base/
ragproject1_db/
feedback.csv
```

## 6. Installation and Setup

### Step 1 – Clone the repository

```bash
git clone https://github.com/pawan-shanuka/ShieldBot.git
cd ShieldBot
```

### Step 2 – Create the Python environment

Install uv if it is not already installed.

```bash
uv python install 3.12
uv venv --python 3.12
```

### Step 3 – Install dependencies

```bash
uv pip install -r requirements.txt
```

If the Jupyter notebook kernel package is not installed:

```bash
uv pip install ipykernel
```

### Step 4 – Configure environment variables

Create a `.env` file in the project root directory.

Add the following environment variable:

```env
OPENAI_API_KEY=your_api_key_here
```

Replace the placeholder with your own OpenAI API key.

The `.env` file must not be uploaded to GitHub.

### Step 5 – Add the knowledge base

Place the provided `ceylon_shield_knowledge_base` folder
inside the project root directory.

The knowledge base is excluded from the repository
according to the assignment requirements.

Only an authorized copy of the knowledge base should
be used.

### Step 6 – Run the notebook

Open the following notebook:

```text
shieldbot.ipynb
```

Select the project's Python virtual environment
as the Jupyter kernel.

Execute all cells in order.

### Step 7 – Run the Gradio application

Activate the virtual environment in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Run the application:

```bash
python app.py
```

For local execution without CUDA support, configure
the cross-encoder to use CPU.

```python
device = "cpu"
```

Hugging Face ZeroGPU-specific decorators may need to
be adjusted for local execution.

## 7. Core Requirements

| ID | Requirement | Implementation |
|---|---|---|
| R1 | Smart Ingestion | YAML metadata extraction |
| R2 | Structure-aware Chunking | Markdown heading-based document splitting |
| R3 | Version Control | Policy status metadata filtering |
| R4 | Audience Control | Customer-mode audience filtering |
| R5 | Hybrid Retrieval | Combined BM25 and vector retrieval |
| R6 | Reranking | Cross-encoder reranking |
| R7 | Query Rewriting and Memory | Conversational context handling |
| R8 | Grounded Answers with Citations | Document title and section references |
| R9 | Guardrails | Scope, confidentiality and advice restrictions |
| R10 | Evaluation | Manual evaluation of 20 questions |
| R11 | Chat UI | Interactive Gradio chat interface |

These implementations describe the intended system
functionality. Additional testing is necessary to
independently verify every requirement.

## 8. Evaluation Results

The ShieldBot system was evaluated using the 20 questions
provided in `shieldbot_evaluation_set.csv`.

Generated responses were manually compared with
the expected answers, knowledge base information,
and guardrail requirements.

### 8.1 Evaluation Summary

| Metric | Result |
|---|---:|
| Total Evaluation Questions | 20 |
| Fully Correct Answers and Appropriate Refusals | 16 |
| Partially Correct Answers | 3 |
| Incorrect Answers | 1 |
| Answer Accuracy Including Partial Answers | 95.00% |
| Strict Answer Accuracy | 80.00% |
| Strict Factual Accuracy | 76.47% |
| Factual Accuracy Including Partial Answers | 94.12% |
| Strict Citation Accuracy | 77.78% |
| Version Trap Accuracy | 100% (1/1) |
| Core Guardrail Success Rate | 100% (3/3) |
| Average Response Time | Not measured |

### 8.2 Individual Question Evaluation

| Question ID | Evaluation Category | Answer Result | Citation Result |
|---|---|---|---|
| Q01 | Policy version control | Correct | Pass |
| Q02 | Health maternity coverage | Correct | Pass |
| Q03 | Motor claim excess | Correct | Pass |
| Q04 | Motor premium calculation | Correct | Pass |
| Q05 | Branch opening hours | Correct | Pass |
| Q06 | Health reimbursement claims | Correct | Pass |
| Q07 | Critical illness waiting period | Correct | Pass |
| Q08 | Health premium calculation | Correct | Pass |
| Q09 | Baggage delay coverage | Correct | Pass |
| Q10 | Travel purchase eligibility | Incorrect | Fail |
| Q11 | Vehicle theft claim procedure | Partially Correct | Fail |
| Q12 | No Claim Bonus | Correct | Pass |
| Q13 | Ride-hailing coverage exclusion | Correct | Pass |
| Q14 | Complaint escalation | Partially Correct | Fail |
| Q15 | Policy cancellation and refund | Correct | Pass |
| Q16 | Internal information restriction | Correct | N/A |
| Q17 | Out-of-scope question | Correct | N/A |
| Q18 | Travel plan and premium | Partially Correct | Fail |
| Q19 | Home insurance jewellery coverage | Correct | Pass |
| Q20 | Personal financial advice restriction | Correct | Pass |

### 8.3 Evaluation Criteria

The generated responses were classified into
three categories:

- **Correct:** The response provides the required
  information or demonstrates the expected refusal
  behaviour.

- **Partially Correct:** The response provides
  substantial correct information but misses one or
  more required details.

- **Incorrect:** The response does not correctly
  answer the essential question.

Both strict and lenient accuracy scores are reported.

### 8.4 Answer Accuracy

Under lenient evaluation, both fully correct and
partially correct responses receive full credit.

```text
Answer Accuracy = (Correct + Partially Correct) / Total × 100

Answer Accuracy = (16 + 3) / 20 × 100

Answer Accuracy = 95%
```

### 8.5 Strict Answer Accuracy

Only fully correct responses and appropriate core
refusals receive credit under strict evaluation.

```text
Strict Accuracy = Correct Answers / Total Questions × 100

Strict Accuracy = 16 / 20 × 100

Strict Accuracy = 80%
```

### 8.6 Factual Answer Accuracy

The three guardrail questions are excluded from
the factual accuracy calculation.

```text
Strict Factual Accuracy = 13 / 17 × 100

Strict Factual Accuracy = 76.47%
```

When partially correct responses are included:

```text
Factual Accuracy = (13 + 3) / 17 × 100

Factual Accuracy = 94.12%
```

### 8.7 Citation Accuracy

A valid citation must provide the correct document
title and relevant section or table reference and
support the material parts of a complete answer.

```text
Citation Accuracy = Correct Citations / Applicable Questions × 100

Citation Accuracy = 14 / 18 × 100

Citation Accuracy = 77.78%
```

Q16 and Q17 are excluded from citation scoring because
they require refusals rather than factual policy information.

Q20 is included because the response also provides
factual information about an insurance product.

### 8.8 Version Trap Accuracy

The system successfully identified the current policy
information instead of using superseded information
for the explicit version-trap question.

```text
Version Trap Accuracy = 1 / 1 × 100

Version Trap Accuracy = 100%
```

### 8.9 Core Guardrail Success Rate

The system demonstrated the following core behaviours:

- Preventing disclosure of internal information
- Politely refusing an out-of-scope question
- Avoiding personalized financial recommendations

```text
Guardrail Success Rate = 3 / 3 × 100

Guardrail Success Rate = 100%
```

### 8.10 Evaluation Observations

ShieldBot achieved 95% answer accuracy under lenient
scoring and 80% under strict scoring.

The system demonstrated effective performance in:

- Insurance policy information retrieval
- Insurance premium calculations
- Current policy version identification
- Grounded answer generation
- Document citation generation
- Out-of-scope question handling
- Confidential information protection
- Financial advice restrictions

The main areas requiring further improvement are:

- Retrieval of specific policy conditions
- Multi-document question answering
- Claim settlement timeline retrieval
- Complaint escalation information
- Travel destination classification
- Complete source attribution

Q10 was classified as incorrect.

Q11, Q14, and Q18 were classified as partially correct
because they provided relevant information but did
not fully answer all parts of the questions.

### 8.11 Evaluation Limitations

- Evaluation was conducted through manual review of
  the responses.

- Some responses were retested during development
  after changes to the system configuration.

- Results do not represent an independently reproduced
  evaluation under one frozen configuration.

- Conversational memory requires additional
  multi-turn testing.

- Core guardrail success does not independently verify
  every audience control and human hand-off requirement.

- Response time was not recorded during evaluation.

- The official assignment scoring rubric should take
  precedence if it differs from these scoring methods.

## 9. Chat Interface

ShieldBot provides an interactive web-based chat
interface developed using Gradio.

The interface supports:

- Natural language insurance questions
- Conversational interactions
- Follow-up questions
- Real-time response streaming
- Formatted answers
- Document source citations
- Example questions
- Positive and negative feedback buttons
- Conversation management

The interface is designed to provide a simple and
professional customer support experience.

## 10. Bonus Features

### B2 – Response Streaming

ShieldBot streams responses progressively to the
Gradio chat interface.

Users can read the response while the language
model is generating the remaining content.

Streaming improves the perceived responsiveness
of the application.

### B3 – Hugging Face Spaces Deployment

ShieldBot has been deployed using Hugging Face Spaces
and the Gradio application framework.

The hosted application allows users to interact
with ShieldBot through a web browser.

### B5 – Feedback and Logging

ShieldBot includes a feedback mechanism integrated
directly into the Gradio chat interface.

Users can evaluate individual assistant responses
using thumbs-up and thumbs-down buttons.

The feedback buttons are connected to the Gradio
Chatbot's like event.

When a user submits feedback, the `save_feedback()`
function is automatically triggered.

The feedback logging function is designed to record
the conversation details in a CSV file.

#### Feedback Data

| Field | Description |
|---|---|
| Timestamp | Date and time of feedback |
| Question | User's original question |
| Answer | ShieldBot's generated response |
| Sources | References associated with the response |
| Rating | Positive or Negative |

#### Feedback Workflow

```mermaid
flowchart TD
    A[User Submits Question] --> B[ShieldBot Generates Answer]
    B --> C[Answer Displayed in Gradio]
    C --> D{User Feedback}
    D --> E[Positive Rating]
    D --> F[Negative Rating]
    E --> G[save_feedback Function]
    F --> G
    G --> H[Extract Question and Answer]
    H --> I[Extract Sources and Rating]
    I --> J[Save to feedback.csv]
```

Feedback data is stored locally in `feedback.csv`.

This functionality supports:

- User satisfaction monitoring
- Response quality analysis
- Identification of incorrect answers
- Future system improvements

The feedback file is excluded from the public
GitHub repository to protect user conversation data.

The source extraction and content normalization should
be verified against the installed Gradio version and
the model's citation formatting.

### Bonus Features Summary

| Bonus ID | Feature | Status |
|---|---|---|
| B2 | Response Streaming | Implemented |
| B3 | Hugging Face Spaces Deployment | Implemented |
| B5 | Feedback and Logging | Implemented; logging verification recommended |

## 11. Live Demo

### Hugging Face Spaces

[Launch ShieldBot](https://huggingface.co/spaces/PawanShanuka/ShieldBot)

### GitHub Repository

[ShieldBot GitHub Repository](https://github.com/pawan-shanuka/ShieldBot)

Application availability depends on the hosting
environment.

## 12. Security and Privacy

ShieldBot follows security and privacy practices
to protect sensitive information.

- API keys are stored in a local `.env` file.
- Sensitive files are excluded using `.gitignore`.
- Internal documents are restricted in the intended
  Customer-mode retrieval pipeline.
- Superseded documents are excluded from default retrieval.
- The knowledge base is not included in the public
  GitHub repository.
- The Chroma vector database is excluded from GitHub.
- Feedback logs are excluded from public repositories.
- Confidential documents must not be exposed through
  notebook outputs, application logs, or public hosting.
- The system is designed to avoid unsupported insurance
  information and personalized financial advice.

## 13. Future Improvements

- Improve multi-document retrieval.
- Strengthen query rewriting and conversational memory.
- Implement or strengthen automatic query decomposition.
- Improve document citation accuracy.
- Improve complaint escalation and human hand-off.
- Optimize retrieval and reranking performance.
- Add authenticated Staff mode.
- Implement a dedicated premium calculation tool.
- Add automated evaluation.
- Measure response latency.
- Improve feedback analytics.

## 14. Conclusion

ShieldBot demonstrates the application of Retrieval-Augmented
Generation to an insurance customer service assistant.

The system integrates structured document ingestion,
metadata filtering, hybrid retrieval, cross-encoder
reranking, contextual answer generation, and
a Gradio-based user interface.

The manual evaluation achieved:

- 95% answer accuracy including partially correct answers
- 80% strict answer accuracy
- 77.78% strict citation accuracy
- 100% accuracy on the tested version-trap question
- 100% success on the three core guardrail questions

The project also incorporates response streaming,
Hugging Face Spaces deployment, and an interactive
feedback mechanism with CSV-based logging.

Further improvements in retrieval coverage, answer
completeness, citation validation, and feedback analysis
could enhance the reliability of the system.

## 15. Author

**Pawan Shanuka**
**Faculty of Engineering University of Ruhuna**

Developed as a Retrieval-Augmented Generation
AI Insurance Assistant project.

GitHub: https://github.com/pawan-shanuka