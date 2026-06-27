# AI-Powered Document Q&A System (RAG API)

A production-grade REST API that implements Retrieval-Augmented Generation (RAG). This system allows users to upload private documents (.txt, .md, .pdf), indexes them using local vector embeddings, and leverages an external Large Language Model (LLM) to answer questions based strictly on the ingested context.

## 🏗️ System Architecture

- **Framework:** FastAPI
- **Vector Database:** ChromaDB (Ephemeral/In-Memory)
- **Embedding Model:** all-MiniLM-L6-v2 (via sentence-transformers)
- **LLM Integration:** OpenAI API (configurable via environment variables)
- **Text Extraction:** pdfplumber (PDFs) and standard UTF-8 parsing

## ⚙️ Local Setup Instructions

### 1. Prerequisites

Ensure you have the following installed on your machine:

- Python 3.9+
- C/C++ Build Tools (Required for compiling local ML libraries. On Debian/Ubuntu: sudo apt-get install build-essential python3-dev)

### 2. Installation

Clone the repository and navigate into the project directory:

```bash
git clone [https://github.com/your-username/rag-document-api.git](https://github.com/your-username/rag-document-api.git)
cd rag-document-api
```

Create and activate an isolated Python virtual environment:

```bash
# Create the environment
python3 -m venv venv

# Activate on macOS/Linux
source venv/bin/activate  

# Activate on Windows
.\venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 3. Environment Configuration

Copy the template environment file to create your active .env file:

```bash
cp .env.example .env
```

Open the .env file and insert your active LLM_API_KEY.

### 4. Running the Application

Start the FastAPI ASGI server:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The API will be available at http://127.0.0.1:8000. You can also view the interactive Swagger UI documentation at http://127.0.0.1:8000/docs.

## 📡 API Documentation & Usage Examples

### 1. Upload a Document

`POST /upload`

Extracts text, chunks it, generates embeddings, and stores them in ChromaDB.

**Request:**

```bash
curl -X POST "[http://127.0.0.1:8000/upload](http://127.0.0.1:8000/upload)" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@sample_data/test_document.txt"
```

**Response (201 Created):**

```json
{
  "message": "File 'test_document.txt' uploaded, chunked into 5 fragments, and indexed successfully."
}
```

### 2. Query the Knowledge Base

`POST /query`

Embeds the user question, retrieves the top 3 semantic matches, and generates an LLM response.

**Request:**

```bash
curl -X POST "[http://127.0.0.1:8000/query](http://127.0.0.1:8000/query)" \
     -H "accept: application/json" \
     -H "Content-Type: application/json" \
     -d '{"question": "What caused the Q3 revenue decline?"}'
```

**Response (200 OK):**

```json
{
  "answer": "Based on the provided documents, the Q3 revenue decline was primarily caused by severe supply chain disruptions and delayed shipping logistics.",
  "sources": [
    "...revenue dropped by 40% in Q3 due to severe supply chain disruptions...",
    "...delayed shipping logistics further compounded the issue..."
  ]
}
```

### 3. System Telemetry Report

`GET /report`

Returns baseline evaluation metrics.

**Request:**

```bash
curl -X GET "[http://127.0.0.1:8000/report](http://127.0.0.1:8000/report)"
```

**Response (200 OK):**

```json
{
  "context_precision": 0.9,
  "faithfulness": 0.85,
  "system_status": "healthy"
}
```
