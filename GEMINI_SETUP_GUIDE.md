# Gemini Setup Guide

This guide will help you configure the LLM-Powered Query Retrieval System to use Google Gemini instead of OpenAI.

## Prerequisites

1. **Python 3.8+** installed on your system
2. **Google AI Studio account** for Gemini API access
3. **Database** (PostgreSQL or SQLite)
4. **Vector Database** (Pinecone or local FAISS)

## Step 1: Get Your Gemini API Key

1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Click "Create API Key"
4. Copy the generated API key

## Step 2: Configure Environment Variables

Open your `.env` file and fill in the following values:

### Required Configuration

```bash
# Gemini Configuration
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-1.5-pro

# Database Configuration (choose one)
# Option 1: SQLite (easier setup)
DATABASE_URL=sqlite:///./query_system.db

# Option 2: PostgreSQL (production recommended)
# DATABASE_URL=postgresql://username:password@localhost:5432/query_system

# Security (generate a secure random string)
SECRET_KEY=your_secure_random_secret_key_here_at_least_32_characters

# Vector Database (choose one)
# Option 1: Local FAISS (no API key needed)
USE_FAISS=true
FAISS_INDEX_PATH=./data/faiss_index

# Option 2: Pinecone (cloud-based)
# PINECONE_API_KEY=your_pinecone_api_key_here
# PINECONE_ENVIRONMENT=your_pinecone_environment
# PINECONE_INDEX_NAME=document-search

# Vector Database Settings
VECTOR_DIMENSION=768  # Gemini embedding dimension
TOP_K_RESULTS=10
SIMILARITY_THRESHOLD=0.7

# Embedding Configuration
EMBEDDING_MODEL=models/embedding-001

# API Configuration
API_V1_STR=/api/v1
PROJECT_NAME=Query Retrieval System
DEBUG=true

# Document Processing
MAX_FILE_SIZE=50000000  # 50MB
ALLOWED_EXTENSIONS=pdf,docx,eml

# Authentication Token (keep this secure)
HACKRX_TOKEN=fd2135ac6c377d60376795f5b74c7c93f669665e8ee222207941beb7c6ea2511
```

## Step 3: Generate a Secure Secret Key

You can generate a secure secret key using Python:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Copy the output and use it as your `SECRET_KEY`.

## Step 4: Install Dependencies

```bash
# Install Python dependencies
pip install -r requirements.txt

# If you're using PostgreSQL, make sure it's installed and running
# For Ubuntu/Debian:
# sudo apt-get install postgresql postgresql-contrib

# For macOS with Homebrew:
# brew install postgresql
```

## Step 5: Database Setup

### Option A: SQLite (Recommended for Development)

No additional setup needed. The database file will be created automatically.

### Option B: PostgreSQL (Recommended for Production)

1. **Install PostgreSQL** (if not already installed)
2. **Create a database:**
   ```bash
   sudo -u postgres psql
   CREATE DATABASE query_system;
   CREATE USER your_username WITH PASSWORD 'your_password';
   GRANT ALL PRIVILEGES ON DATABASE query_system TO your_username;
   \q
   ```
3. **Update your DATABASE_URL** in `.env`:
   ```bash
   DATABASE_URL=postgresql://your_username:your_password@localhost:5432/query_system
   ```

## Step 6: Vector Database Setup

### Option A: Local FAISS (Recommended for Development)

No additional setup needed. FAISS will create local index files.

### Option B: Pinecone (Recommended for Production)

1. **Sign up for Pinecone** at [pinecone.io](https://www.pinecone.io/)
2. **Get your API key** from the Pinecone console
3. **Create an index** with:
   - Dimension: 768 (for Gemini embeddings)
   - Metric: cosine
4. **Update your .env** with Pinecone credentials

## Step 7: Initialize the Database

```bash
# Run database migrations
python -m alembic upgrade head
```

## Step 8: Test Your Setup

```bash
# Run the application
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Visit `http://localhost:8000/docs` to see the API documentation.

## Step 9: Test API Endpoints

### Health Check

```bash
curl http://localhost:8000/health
```

### Upload a Document

```bash
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -H "Authorization: Bearer fd2135ac6c377d60376795f5b74c7c93f669665e8ee222207941beb7c6ea2511" \
  -F "file=@your_document.pdf"
```

### Ask a Question

```bash
curl -X POST "http://localhost:8000/api/v1/search/query" \
  -H "Authorization: Bearer fd2135ac6c377d60376795f5b74c7c93f669665e8ee222207941beb7c6ea2511" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'
```

## Troubleshooting

### Common Issues

1. **"Invalid API key" error**

   - Double-check your Gemini API key
   - Make sure there are no extra spaces in the `.env` file

2. **Database connection errors**

   - Verify your database is running
   - Check the DATABASE_URL format
   - For PostgreSQL, ensure the user has proper permissions

3. **Vector database errors**

   - For FAISS: Ensure the data directory exists and is writable
   - For Pinecone: Verify your API key and index configuration

4. **Import errors**
   - Run `pip install -r requirements.txt` again
   - Check that you're using the correct Python environment

### Performance Tips

1. **Use PostgreSQL for production** - Better performance and reliability
2. **Use Pinecone for production** - Better scalability for large document collections
3. **Adjust batch sizes** based on your system resources
4. **Monitor token usage** to manage API costs

## Environment Variables Reference

| Variable           | Description                         | Required | Default          |
| ------------------ | ----------------------------------- | -------- | ---------------- |
| `GEMINI_API_KEY`   | Your Gemini API key                 | Yes      | -                |
| `GEMINI_MODEL`     | Gemini model to use                 | No       | `gemini-1.5-pro` |
| `DATABASE_URL`     | Database connection string          | Yes      | -                |
| `SECRET_KEY`       | JWT secret key                      | Yes      | -                |
| `USE_FAISS`        | Use local FAISS instead of Pinecone | No       | `false`          |
| `PINECONE_API_KEY` | Pinecone API key                    | No       | -                |
| `VECTOR_DIMENSION` | Embedding vector dimension          | No       | `768`            |
| `DEBUG`            | Enable debug mode                   | No       | `false`          |

## Next Steps

1. **Upload some documents** using the `/api/v1/documents/upload` endpoint
2. **Test queries** using the `/api/v1/search/query` endpoint
3. **Monitor performance** and adjust configuration as needed
4. **Set up monitoring** for production deployments

For more detailed API documentation, visit `http://localhost:8000/docs` when the server is running.
