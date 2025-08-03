# Product Overview

## LLM-Powered Intelligent Query-Retrieval System

This is a FastAPI-based document processing and Q&A system that enables intelligent querying of uploaded documents using Large Language Models and vector embeddings.

### Core Functionality

- **Document Processing**: Supports PDF, DOCX, and email (.eml) file formats
- **Text Extraction**: Automated text extraction with chunking for optimal embedding
- **Vector Search**: Uses embeddings (OpenAI text-embedding-ada-002) with Pinecone/FAISS for similarity search
- **Intelligent Q&A**: LLM-powered question answering with source attribution and confidence scoring
- **RESTful API**: Clean API design with comprehensive documentation via FastAPI

### Key Features

- Document upload and processing pipeline
- Contextual question answering with explanations
- Source chunk attribution and confidence scoring
- Token-based authentication
- Health monitoring and error handling
- Support for batch question processing

### Target Use Cases

- Document analysis and information retrieval
- Compliance and legal document querying
- HR policy and procedure assistance
- Insurance document processing
- Knowledge base creation and querying
