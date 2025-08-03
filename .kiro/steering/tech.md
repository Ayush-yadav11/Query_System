# Technology Stack

## Framework & Core Libraries

- **FastAPI**: Modern Python web framework with automatic API documentation
- **Uvicorn**: ASGI server for running the FastAPI application
- **Pydantic**: Data validation and settings management using Python type annotations
- **SQLAlchemy**: SQL toolkit and ORM with PostgreSQL support
- **Alembic**: Database migration tool for SQLAlchemy

## AI & ML Stack

- **OpenAI API**: GPT-4 Turbo for question answering and text generation
- **OpenAI Embeddings**: text-embedding-ada-002 for vector representations
- **Pinecone**: Managed vector database for similarity search
- **FAISS**: Alternative vector search library (Facebook AI Similarity Search)
- **Sentence Transformers**: Additional embedding model support

## Document Processing

- **PyPDF2**: PDF text extraction
- **python-docx**: Microsoft Word document processing
- **email**: Built-in Python library for email (.eml) file parsing

## Database & Storage

- **PostgreSQL**: Primary database (via psycopg2-binary)
- **SQLAlchemy**: ORM and database abstraction layer

## Security & Authentication

- **python-jose**: JWT token handling
- **passlib**: Password hashing with bcrypt
- **HTTPBearer**: FastAPI security scheme for token authentication

## Development & Testing

- **pytest**: Testing framework with async support (pytest-asyncio)
- **black**: Code formatting
- **flake8**: Code linting
- **python-dotenv**: Environment variable management

## Common Commands

### Development Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run development server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Run with Python directly
python -m app.main
```

### Code Quality

```bash
# Format code
black app/

# Lint code
flake8 app/

# Run tests
pytest
```

### Database Operations

```bash
# Generate migration
alembic revision --autogenerate -m "description"

# Apply migrations
alembic upgrade head
```

## Configuration

- Environment variables managed via `.env` file
- Settings centralized in `app/core/config.py` using Pydantic Settings
- Database URL, API keys, and security tokens configured via environment
