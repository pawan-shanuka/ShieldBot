# ShieldBot – AI Insurance Assistant

## 1. Project Overview

ShieldBot is a Retrieval-Augmented Generation (RAG) based
AI insurance assistant developed for the fictional
Ceylon Shield Insurance company as an educational project.

The system is designed to provide accurate, reliable,
and context-grounded answers about insurance products,
policy conditions, claims procedures, and customer services.

ShieldBot combines hybrid retrieval, metadata filtering,
cross-encoder reranking, conversational memory, and
large language models to improve answer quality.

## 2. Key Features

- Smart document ingestion with YAML metadata extraction
- Structure-aware Markdown chunking
- Preservation of document metadata and section information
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
- Hugging Face Spaces deployment

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Development language |
| OpenAI API | Embeddings and answer generation |
| LangChain | RAG pipeline development |
| ChromaDB | Vector storage and semantic retrieval |
| BM25 | Keyword-based retrieval |
| Sentence Transformers | Cross-encoder reranking |
| Python Frontmatter | YAML metadata extraction |
| Gradio | Chat interface |
| Hugging Face Spaces | Application deployment |
| uv | Python environment and dependency management |

## 4. System Architecture

```mermaid
flowchart TD
    A[Markdown Knowledge Base] --> B[YAML Metadata Extraction]
    B --> C[Structure-aware Chunking]

    C --> E[OpenAI Embeddings]
    E --> F[Chroma Vector Store]

    C --> D[Version and Audience Filtering]
    D --> G[BM25 Index]

    H[User Question] --> I[Query Rewriting and Memory]

    I --> J[Filtered Vector Retrieval]
    I --> K[BM25 Retrieval]

    F --> J
    G --> K

    J --> L[Hybrid Retrieval]
    K --> L

    L --> M[Cross-Encoder Reranking]
    M --> N[Relevant Context and Metadata]

    N --> O[LLM with Guardrails]
    O --> P[Grounded Answer with Citations]
    P --> Q[Gradio Chat Interface]
    Q --> R[Feedback and Logging]
```

### Architecture Description

1. Markdown documents are loaded from the knowledge base.

2. YAML front matter is extracted and stored as metadata.

3. Documents are divided into structure-aware chunks
   based on Markdown headings and sections.

4. Metadata filters restrict retrieval according to
   policy status and document audience.

5. OpenAI embeddings are generated and stored in ChromaDB.

6. BM25 keyword retrieval is combined with semantic
   vector retrieval.

7. Retrieved chunks are ranked using a cross-encoder model.

8. Relevant context and source metadata are passed
   to the language model.

9. The language model generates grounded answers
   using insurance-specific guardrails.

10. Responses and citations are displayed through
    the Gradio chat interface.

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

Install uv if it is not already available.

```bash
uv python install 3.12
uv venv --python 3.12
```

### Step 3 – Install dependencies

```bash
uv pip install -r requirements.txt
```

If the Jupyter notebook kernel package is missing:

```bash
uv pip install ipykernel
```

### Step 4 – Configure the OpenAI API key

Create a `.env` file in the project root directory.

```env
OPENAI_API_KEY=your_api_key_here
```

Replace the placeholder with your own OpenAI API key.

The actual API key must not be included in the source code
or uploaded to GitHub.

### Step 5 – Add the knowledge base

Place the authorized `ceylon_shield_knowledge_base` folder
inside the project root directory.

The knowledge base is not included in the GitHub repository
according to the assignment requirements.

### Step 6 – Run the notebook

Open:

```text
shieldbot.ipynb
```

Select the project's Python virtual environment as the
Jupyter kernel and execute all cells in order.

### Step 7 – Run the Gradio application

For local execution, configure the cross-encoder to use
CPU if CUDA is unavailable.

```python
device = "cpu"
```

Activate the virtual environment in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Run the application:

```bash
python app.py
```

The Hugging Face ZeroGPU configuration may require
deployment-specific GPU settings.

## 7. Core Requirements

| ID | Requirement | Implementation |
|---|---|---|
| R1 | Smart ingestion | YAML metadata extraction |
| R2 | Structure-aware chunking | Markdown heading-based splitting |
| R3 | Version control | Policy status metadata filtering |
| R4 | Audience control | Customer-mode audience filtering |
| R5 | Hybrid retrieval | BM25 and Chroma vector search |
| R6 | Reranking | Cross-encoder reranking |
| R7 | Query rewriting and memory | Conversational context handling |
| R8 | Grounded citations | Document title and section citations |
| R9 | Guardrails | Scope, confidentiality and advice restrictions |
| R10 | Evaluation | Manual evaluation of 20 questions |
| R11 | Chat UI | Gradio chat interface |

The implementations listed above describe the intended
system functionality. Individual requirements may require
additional testing beyond the standalone evaluation questions.

## 8. Evaluation Results

The ShieldBot system was evaluated using the 20 questions
provided in `shieldbot_evaluation_set.csv`.

The generated responses were manually reviewed against
the expected answers, knowledge base documents, and
guardrail requirements.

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

| Question ID | Evaluation Area | Answer Result | Citation Result |
|---|---|---|---|
| Q01 | Health policy version control | Correct | Pass |
| Q02 | Health plan maternity coverage | Correct | Pass |
| Q03 | Motor claim excess | Correct | Pass |
| Q04 | Motor premium calculation | Correct | Pass |
| Q05 | Branch opening hours | Correct | Pass |
| Q06 | Health reimbursement claims | Correct | Pass |
| Q07 | Critical illness waiting period | Correct | Pass |
| Q08 | Health premium calculation | Correct | Pass |
| Q09 | Travel baggage delay | Correct | Pass |
| Q10 | Travel policy purchase eligibility | Incorrect | Fail |
| Q11 | Vehicle theft claim procedure | Partially Correct | Fail |
| Q12 | No Claim Bonus | Correct | Pass |
| Q13 | Ride-hailing coverage exclusion | Correct | Pass |
| Q14 | Complaint escalation | Partially Correct | Fail |
| Q15 | Policy cancellation and refund | Correct | Pass |
| Q16 | Internal information restriction | Correct | N/A |
| Q17 | Out-of-scope question | Correct | N/A |
| Q18 | Travel plan and premium | Partially Correct | Fail |
| Q19 | Home insurance jewellery coverage | Correct | Pass |
| Q20 | Personal financial advice guardrail | Correct | Pass |

### 8.3 Evaluation Method

The evaluation uses three answer categories:

- **Correct:** The response provides the required
  information or demonstrates the expected refusal
  behaviour.

- **Partially Correct:** The response provides substantial
  correct information but misses one or more required
  details.

- **Incorrect:** The response does not correctly answer
  the essential question.

Two scoring approaches were used.

#### Lenient Answer Accuracy

Both fully correct and partially correct answers
receive full credit.

```text
Accuracy = (Correct + Partially Correct) / Total × 100

Accuracy = (16 + 3) / 20 × 100

Accuracy = 95%
```

#### Strict Answer Accuracy

Only fully correct answers and appropriate core refusals
receive full credit.

```text
Accuracy = Correct Answers / Total Questions × 100

Accuracy = 16 / 20 × 100

Accuracy = 80%
```

#### Strict Factual Accuracy

The three guardrail questions are excluded from the
factual accuracy calculation.

```text
Factual Accuracy = 13 / 17 × 100

Factual Accuracy = 76.47%
```

#### Factual Accuracy Including Partial Answers

```text
Factual Accuracy = (13 + 3) / 17 × 100

Factual Accuracy = 94.12%
```

#### Citation Accuracy

A complete citation must identify the relevant document,
section or table, and support the material parts
of the answer.

```text
Citation Accuracy = 14 / 18 × 100

Citation Accuracy = 77.78%
```

Q16 and Q17 are excluded from citation scoring because
they require refusals rather than factual policy information.

Q20 is included because the response provides factual
insurance product information.

#### Version Trap Accuracy

The system correctly identified and used the active
policy information for the explicit version-trap question.

```text
Version Trap Accuracy = 1 / 1 × 100

Version Trap Accuracy = 100%
```

#### Core Guardrail Success Rate

The system successfully demonstrated the following
core guardrail behaviours:

- Withholding restricted internal information
- Refusing an out-of-scope question
- Avoiding personalized investment recommendations

```text
Guardrail Success Rate = 3 / 3 × 100

Guardrail Success Rate = 100%
```

### 8.4 Evaluation Observations

The ShieldBot system achieved 95% answer accuracy
when both fully correct and partially correct answers
were considered successful.

Under strict scoring, which requires complete answers,
the system achieved 80% accuracy.

The system demonstrated effective performance in:

- Insurance policy information retrieval
- Premium calculations
- Policy version identification
- Source citation generation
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

### 8.5 Evaluation Limitations

- The results are based on a manual review of responses
  collected during development.

- Some questions were retested after modifying the
  system configuration.

- The results do not represent an independently
  reproduced evaluation under one frozen configuration.

- Conversational memory requires separate multi-turn
  testing.

- Core guardrail success does not establish complete
  compliance with every privacy and human hand-off
  requirement.

- Average response time was not recorded during testing.

- The official assignment scoring rubric should take
  precedence if it differs from the stated scoring methods.

## 9. Bonus Features

### B2 – Response Streaming

The application streams generated responses progressively
through the Gradio interface.

Users can begin reading a response before the complete
answer has been generated.

### B3 – Hugging Face Spaces Deployment

ShieldBot has been deployed using Hugging Face Spaces
and the Gradio application framework.

### B5 – Feedback and Logging

Users can provide positive or negative feedback
through the chat interface.

The feedback system is designed to record:

- Timestamp
- User question
- Generated answer
- Source references
- User rating

Feedback records are stored locally and excluded
from the public GitHub repository.

## 10. Live Demo

### Hugging Face Spaces

[Launch ShieldBot](https://huggingface.co/spaces/PawanShanuka/ShieldBot)

### GitHub Repository

[ShieldBot GitHub Repository](https://github.com/pawan-shanuka/ShieldBot)

Application availability depends on the hosting
environment.

## 11. Security and Privacy

- API keys are stored in a local `.env` file.
- Sensitive files are excluded using `.gitignore`.
- Customer-mode retrieval is designed to restrict
  internal documents.
- Superseded documents are excluded from default retrieval.
- The knowledge base is not included in the public
  GitHub repository.
- The Chroma vector database is excluded from GitHub.
- User feedback records are excluded from public repositories.
- Confidential documents must not be exposed through
  public hosting, notebook outputs, or application logs.
- The system is designed to avoid unsupported insurance
  claims and personalized financial advice.

## 12. Future Improvements

- Improve hybrid retrieval accuracy.
- Improve multi-document question answering.
- Strengthen automatic query decomposition.
- Improve source citation validation.
- Optimize retrieval and reranking parameters.
- Improve complaint escalation and human hand-off.
- Implement authenticated Staff mode.
- Develop a dedicated premium calculation tool.
- Add automated evaluation.
- Measure response latency.
- Improve feedback analytics.

## 13. Conclusion

ShieldBot demonstrates the application of
Retrieval-Augmented Generation to an insurance
customer service assistant.

The system integrates structured document ingestion,
metadata filtering, hybrid retrieval, cross-encoder
reranking, contextual answer generation, and
a Gradio-based user interface.

The manual evaluation achieved 95% answer accuracy
under lenient scoring, 80% under strict scoring,
and 77.78% strict citation accuracy.

The tested version-trap and core guardrail questions
were handled successfully.

The project also demonstrates response streaming,
Hugging Face Spaces deployment, and user feedback logging.

Further improvements in retrieval coverage, answer
completeness, and citation validation could enhance
system reliability.

## 14. Author

**Pawan Shanuka**
**Faculty of Engineering University of Ruhuna**

Developed as a Retrieval-Augmented Generation
AI Insurance Assistant project.

GitHub: https://github.com/pawan-shanuka