"""voice-rag-agent: a phone-answering voice agent grounded in a real hybrid-RAG
knowledge base, with genuine barge-in interruption handling.

Pipeline: caller audio (.wav) -> local Whisper STT -> hybrid dense+BM25
retrieval over a SQLite-backed knowledge base -> answer synthesis (template
fallback by default, pluggable LLM provider) -> local pyttsx3 TTS.
"""

__version__ = "0.1.0"
