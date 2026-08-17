"""Command-line entry points: ingest the knowledge base, run one demo call
turn end-to-end from a .wav file, or serve the FastAPI app."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(help="voice-rag-agent: a phone-answering voice agent over a hybrid-RAG knowledge base.")


@app.command()
def ingest(
    docs_dir: Path = typer.Option(Path("kb_docs"), help="Folder of .txt knowledge-base documents"),
    index_dir: Path = typer.Option(Path("var/kb_index"), help="Output directory for the built index"),
) -> None:
    """Build (or rebuild) the hybrid-RAG knowledge-base index from a folder of documents."""
    from voice_rag_agent.kb.ingest import build_index

    n_chunks = build_index(docs_dir, index_dir)
    typer.echo(f"Indexed {n_chunks} chunks from {docs_dir} -> {index_dir}")


@app.command()
def call(
    audio: Path = typer.Argument(..., help="Path to the caller's question, as a .wav file"),
    index_dir: Path = typer.Option(Path("var/kb_index"), help="KB index directory (built via `ingest`)"),
    db_path: Path = typer.Option(Path("var/calls.db"), help="SQLite call-log database path"),
    audio_out_dir: Path = typer.Option(Path("var/audio_out"), help="Where synthesized response .wav files go"),
    interrupt_audio: Path | None = typer.Option(None, help="Optional caller interruption .wav, for a barge-in demo"),
    interrupt_offset_ms: int = typer.Option(1000, help="Simulated offset (ms into agent playback) the interruption arrives at"),
) -> None:
    """Run one full end-to-end call turn from a .wav question file: STT ->
    hybrid retrieval -> answer synthesis -> TTS, printing every stage's
    real output. This is the demo command shown in the README."""
    from voice_rag_agent.pipeline import VoiceAgentPipeline

    if not Path(index_dir, "index.db").exists():
        typer.echo(f"No KB index found at {index_dir} -- run `voice-rag-agent ingest` first.", err=True)
        raise typer.Exit(code=1)

    pipeline = VoiceAgentPipeline(kb_index_dir=index_dir, db_path=db_path, audio_out_dir=audio_out_dir)
    call_id = pipeline.start_call()

    result = pipeline.handle_turn(
        call_id,
        turn_number=1,
        caller_audio_path=audio,
        interrupt_audio_path=interrupt_audio,
        interrupt_offset_ms=interrupt_offset_ms if interrupt_audio else None,
    )
    pipeline.end_call(call_id, final_status="completed")

    typer.echo(f"Call ID: {call_id}")
    typer.echo(f"Caller said: {result.transcript!r}")
    typer.echo(f"Outcome: {result.outcome}")
    typer.echo(f"Retrieved source chunk IDs: {result.source_ids}")
    typer.echo(f"Agent response: {result.response_text}")
    typer.echo(f"Latency (end-of-speech -> response ready): {result.latency_ms:.1f} ms")
    typer.echo(f"TTS render time (not counted in the latency above): {result.tts_render_ms:.1f} ms")
    typer.echo(f"Response audio written to: {result.audio_out_path}")
    if interrupt_audio:
        typer.echo(f"Interrupted: {result.interrupted}")
        if result.bargein:
            typer.echo(f"  playback stopped at: {result.bargein.playback_stopped_at_ms} ms")
            typer.echo(f"  reaction latency: {result.bargein.reaction_latency_ms} ms")
            typer.echo(f"  false trigger suppressed: {result.bargein.false_trigger_suppressed}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Run the FastAPI app (POST /voice/incoming, WebSocket /voice/{id}/stream, etc.)."""
    import uvicorn

    uvicorn.run("voice_rag_agent.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
