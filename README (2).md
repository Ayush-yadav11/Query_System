# LLM-Powered Intelligent Query-Retrieval System

A FastAPI-based document processing and Q&A system that enables intelligent querying of uploaded documents using Large Language Models and vector embeddings.

## What it does

Upload a document and ask a question about it. Four stages run in order: embed the chunks, search them semantically, infer with the LLM, then synthesise an answer with its sources and a confidence score. FastAPI serves the API, OpenAI provides the embeddings, Pinecone or FAISS holds the vectors, and PostgreSQL holds users and tokens.

## My role

This repository is a joint build.

- **Ayush Yadav:** _to be filled in_
- **Shubhankar Vyas:** _to be filled in_

> Ayush: fill in the two lines above before this page goes in front of anyone, then delete this note. What the repository itself shows: 6 commits by shubhankarvyas and 1 by Ayush Yadav.

## Features

- **Document Processing**: Supports PDF, DOCX, and email (.eml) file formats
- **Text Extraction**: Automated text extraction with chunking for optimal embedding
- **Vector Search**: Uses embeddings (OpenAI text-embedding-ada-002) with Pinecone/FAISS for similarity search
- **Intelligent Q&A**: LLM-powered question answering with source attribution and confidence scoring
- **Enhanced Validation**: Comprehensive request validation and error handling
- **RESTful API**: Clean API design with comprehensive documentation via FastAPI

## Quick Start

### 1. Setup

Run the setup script to create a virtual environment and install dependencies:

```bash
./setup.sh
```

### 2. Configuration

Update the `.env` file with your API keys and configuration:

```bash
cp .env.example .env
# Edit .env with your actual API keys
```

Required environment variables:

- `OPENAI_API_KEY`: Your OpenAI API key
- `PINECONE_API_KEY`: Your Pinecone API key
- `PINECONE_ENVIRONMENT`: Your Pinecone environment
- `DATABASE_URL`: PostgreSQL database connection string
- `SECRET_KEY`: Secret key for JWT tokens
- `HACKRX_TOKEN`: Authentication token for API access

### 3. Run the Application

Start the development server:

```bash
./run.sh
```

The API will be available at:

- **API Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

### 4. Run Tests

Execute validation tests and code quality checks:

```bash
./test.sh
```

## API Usage

### Authentication

All API endpoints require authentication using a Bearer token:

```bash
curl -H "Authorization: Bearer YOUR_HACKRX_TOKEN" \
     http://localhost:8000/api/v1/hackrx/status
```

### Main Endpoint

**POST** `/api/v1/hackrx/run`

Process a document and answer questions:

```json
{
  "documents": "https://example.com/document.pdf",
  "questions": [
    "What is this document about?",
    "Who is the author?",
    "What are the key findings?"
  ]
}
```

Response:

```json
{
  "answers": [
    "This document is about...",
    "The author is...",
    "The key findings are..."
  ]
}
```

## Enhanced Validation Features

The system includes comprehensive validation and error handling:

### Request Validation

- **URL Validation**: Checks document URL format, accessibility, and file constraints
- **Content Sanitization**: Removes potentially malicious content from inputs
- **File Size Limits**: Enforces maximum file size limits (50MB by default)
- **Format Support**: Validates supported file formats (PDF, DOCX, EML)

### Error Handling

- **Detailed Error Responses**: Provides actionable error messages with suggestions
- **Request Tracking**: Each request gets a unique ID for tracking and debugging
- **Validation Errors**: Specific field-level validation errors with suggestions
- **Processing Errors**: Detailed error information for document processing failures

### Security Features

- **Input Sanitization**: Removes XSS and injection attack vectors
- **URL Security**: Prevents SSRF attacks and validates URL schemes
- **Content Filtering**: Detects and blocks potentially malicious content

## Project Structure

```
app/
├── main.py                 # Application entry point and FastAPI setup
├── core/                   # Core application components
│   ├── config.py          # Settings and configuration management
│   ├── database.py        # Database connection and session management
│   ├── logging.py         # Logging configuration
│   └── validation.py      # Enhanced validation utilities
├── api/                   # API layer
│   └── v1/                # API version 1
│       ├── api.py         # Main API router
│       └── endpoints/     # Individual endpoint modules
│           ├── documents.py    # Document management endpoints
│           ├── hackrx.py      # HackRX specific endpoints
│           └── search.py      # Search and query endpoints
├── models/                # Data models
│   ├── database.py        # SQLAlchemy database models
│   └── schemas.py         # Pydantic request/response models
└── services/              # Business logic layer
    ├── document_processor.py  # Document parsing and text extraction
    ├── embedding_service.py   # Text embedding generation
    ├── llm_service.py         # LLM integration and Q&A
    └── vector_database.py     # Vector storage and similarity search
```

## Development

### Virtual Environment

The project uses a Python virtual environment located in the `venv/` directory. All scripts automatically activate this environment.

### Code Quality

The project includes code quality tools:

- **Black**: Code formatting
- **Flake8**: Code linting
- **Pytest**: Testing framework

Run quality checks:

```bash
source venv/bin/activate
black app/
flake8 app/ --max-line-length=120
pytest
```

### Adding New Features

1. Update the requirements in `requirements.txt`
2. Add new endpoints in `app/api/v1/endpoints/`
3. Create corresponding Pydantic models in `app/models/schemas.py`
4. Add business logic in `app/services/`
5. Write tests and update documentation

## Technology Stack

- **FastAPI**: Modern Python web framework
- **Uvicorn**: ASGI server
- **Pydantic**: Data validation and settings management
- **SQLAlchemy**: SQL toolkit and ORM
- **OpenAI API**: GPT-4 Turbo for question answering
- **Pinecone**: Managed vector database
- **PostgreSQL**: Primary database
- **Alembic**: Database migration tool

## License

This project is licensed under the MIT License.

## Support

For issues and questions:

1. Check the API documentation at `/docs`
2. Review the error messages for actionable suggestions
3. Check the logs for detailed error information
4. Use the request ID provided in error responses for tracking

