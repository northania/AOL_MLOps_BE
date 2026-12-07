"""Vercel FastAPI entrypoint exposing the JakartaAir ASGI application."""

from api.main import app

__all__ = ["app"]
