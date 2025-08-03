# Project Structure

## Directory Organization

The project follows a clean, modular FastAPI architecture with clear separation of concerns:

```
app/
├── main.py                 # Application entry point and FastAPI setup
├── core/                   # Core application components
│   ├── config.py          # Settings and configuration management
│   ├── database.py        # Database connection and session management
│   └── logging.py         # Logging configuration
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

## Architectural Patterns

### Layered Architecture

- **API Layer**: FastAPI routers and endpoints (`api/`)
- **Service Layer**: Business logic and external integrations (`services/`)
- **Data Layer**: Database models and schemas (`models/`)
- **Core Layer**: Configuration, database, logging (`core/`)

### Dependency Injection

- Database sessions injected via `get_db()` dependency
- Authentication handled through `verify_token()` dependency
- Settings accessed via global `settings` instance

### Request/Response Models

- All API endpoints use Pydantic models for validation
- Separate request and response models for clear contracts
- Comprehensive error response models

## File Naming Conventions

- **Snake case** for all Python files and directories
- **Descriptive names** that clearly indicate purpose
- **Plural names** for collections (endpoints, models, services)
- **Singular names** for individual modules (config, database, logging)

## Import Organization

- Standard library imports first
- Third-party imports second
- Local application imports last
- Relative imports used within the app package (`from ..core import config`)

## Configuration Management

- All settings centralized in `app/core/config.py`
- Environment-based configuration using Pydantic Settings
- Type hints and validation for all configuration values
- Sensible defaults where appropriate

## Error Handling

- Consistent error response format using `ErrorResponse` model
- HTTP status codes follow REST conventions
- Detailed error messages for development, sanitized for production
- Proper exception handling in service layer

## Testing Structure

- Tests should mirror the application structure
- Use pytest with async support for endpoint testing
- Mock external services (OpenAI, Pinecone) in tests
- Separate unit tests for services and integration tests for endpoints
