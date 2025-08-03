"""
Main API router
"""

from fastapi import APIRouter
from .endpoints import hackrx, documents, search, health

api_router = APIRouter()

# Include endpoint routers
api_router.include_router(hackrx.router, prefix="/hackrx", tags=["HackRX"])
api_router.include_router(documents.router, prefix="/documents", tags=["Documents"])
api_router.include_router(search.router, prefix="/search", tags=["Search"])
api_router.include_router(health.router, prefix="/health", tags=["Health & Monitoring"])
