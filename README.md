# voice-rag-agent

A phone-answering voice agent that answers from a **real knowledge base**
via hybrid dense+BM25 retrieval, with **genuine barge-in handling** rather
than a scripted turn-taking demo. Every stage — speech-to-text, retrieval,
answer synthesis, text-to-speech, and the barge-in detector — runs fully
offline against real audio files, with zero API keys required.

Built as project 9 of a 20-project portfolio (`Group B — RAG, Agents &
MCP`), against the spec `09-voice-agent-backed-by-your-rag-stack.md`.

## What's genuinely real vs. what's simulated

This project has no Twilio account and no live microphone — everything is
exercised through audio *files*, per the environment's constraints. Being
specific about what that means:

**Fully real, running locally, no API key:**
- Speech-to-text: [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  (`tiny` model, CPU, int8), with a real VAD filter and real confidence
  scoring (`no_speech_prob`, `avg_logprob`).
- Text-to-speech: `pyttsx3` over the local Windows SAPI5 voice — produces
  genuinely playable `.wav` files.
- Retrieval: real `sentence-transformers` (all-MiniLM-L6-v2) dense
  embeddings + real BM25 (`rank_bm25`), fused with Reciprocal Rank Fusion,
  over a real SQLite-backed index built from eight real knowledge-base
  articles (`kb_docs/`).
- Answer synthesis: a deterministic template provider that embeds the
  retrieved passage's text **verbatim** — this is the default and what
  every test in this repo exercises, so the loop runs with zero network
  dependency.
- Barge-in detection: real RMS energy analysis over real PCM samples, plus
  a real STT confidence check, to decide whether a caller clip is a
  genuine interruption or background noise.
- Call persistence: real SQLite, matching the spec's `calls`/`call_turns`
  data model.

**Simulated, with the simplification documented in code:**
- **Telephony.** There's no Twilio account in this environment (the spec's
  own Risks section flags telephony costs as something to budget for
  separately). `POST /voice/incoming` and the `/voice/{id}/stream`
  WebSocket are realistic stand-ins for a provider's call-start webhook
  and Media Streams socket — same shapes (JSON events, raw PCM chunks) —
  but nothing dials a real phone number.
- **Barge-in timing.** With no live mic, a caller "interrupting" the agent
  is modeled as a pre-recorded clip arriving at a fixed offset into a
  virtual playback timeline (the agent's TTS output cut into 250ms
  frames), rather than a real-time audio stream. The signal processing
  and STT run for real; only the "simultaneity" is staged. See
  `bargein.py`'s module docstring.
- **Streaming TTS.** `pyttsx3` renders a complete file rather than
  streaming audio incrementally, so `tts_render_ms` (full synthesis time)
  is tracked separately from the latency metric, which measures decision
  latency only — see `pipeline.py`'s module docstring for the exact
  boundary.
- **Streaming STT partials.** The WebSocket endpoint pushes a partial
  transcript by re-running STT on the audio accumulated so far each time a
  chunk arrives — genuinely incremental, but not a low-latency streaming
  ASR decoder.

**Improves with an API key, not required:** set `ANTHROPIC_API_KEY` and
`AnthropicProvider` is used automatically instead of the template fallback,
producing a more natural spoken answer from the same retrieved passages
(same grounding guarantee — the LLM is only ever shown passages the
retriever actually returned). No key is configured in this development
environment, so every demo run and every test below uses the deterministic
fallback.

## Architecture

```
 caller .wav
     |
     v
+-------------+     +----------------------+     +--------------------+
|  stt.py     |---->|  kb/retrieve.py      |---->|  answer.py         |
|  faster-    |     |  hybrid dense+BM25   |     |  template fallback |
|  whisper    |     |  + RRF fusion        |     |  or AnthropicProv. |
+-------------+     +----------------------+     +--------------------+
                             ^                             |
                             |                             v
                     +----------------+          +-------------------+
                     |  kb/storage.py |          |  tts.py           |
                     |  SQLite index  |          |  pyttsx3 -> .wav  |
                     +----------------+          +-------------------+
                                                            |
                              +-----------------------------+
                              v
                     +-------------------+     +------------------------+
                     |  bargein.py       |     |  db.py                 |
                     |  RMS energy + STT |     |  calls / call_turns    |
                     |  confidence check |     |  (SQLite)              |
                     +-------------------+     +------------------------+

 pipeline.py (VoiceAgentPipeline) orchestrates all of the above.
 api.py exposes it over FastAPI: POST /voice/incoming, WebSocket
 /voice/{id}/stream, POST /voice/{id}/turn, POST /answer.
 cli.py exposes `ingest`, `call` (the README demo below), and `serve`.
```

Component-to-spec mapping (section 5):
| Spec component | This repo |
|---|---|
| Telephony webhook | `api.py`: `POST /voice/incoming` |
| Streaming STT | `stt.py` (faster-whisper) + `api.py`'s WebSocket partials |
| RAG backend | `kb/` (hybrid retrieval) + `answer.py` (citation pattern) |
| TTS | `tts.py` (pyttsx3, frame-sliced for the barge-in timeline) |
| Barge-in detector | `bargein.py` |

## Install

Requires Python 3.10+. A dedicated virtual environment is strongly
recommended — see "A note on the environment" below for why.

```bash
git clone https://github.com/HamzaOuadid/voice-rag-agent.git
cd voice-rag-agent
python -m venv .venv
./.venv/Scripts/pip install -e ".[dev,llm]"    # PowerShell/cmd
# or: source .venv/Scripts/activate && pip install -e ".[dev,llm]"
```

The `llm` extra installs the `anthropic` SDK (only used if
`ANTHROPIC_API_KEY` is set); it's optional and everything works without it.

### A note on the environment

This machine has a large shared global Python install used by several
other portfolio projects. During development, `pip install faster-whisper`
pulled in `onnxruntime`, which downgraded the global `protobuf` and broke
`sentence-transformers`' import chain (`transformers` needs
`google.protobuf.runtime_version`, added in protobuf 5.27+, while
`onnxruntime` is happy with an older one). Rather than keep fighting that
system-wide conflict — and risk breaking the other finished sibling
projects that share the interpreter — this project uses its own `.venv`
with `protobuf>=5.27,<6` pinned explicitly in `pyproject.toml`. This is
also just the correct call for a portfolio piece regardless: isolated,
reproducible dependencies.

## Usage: real end-to-end demo

Every command below was actually run to produce the output shown — nothing
here is invented. All commands use the project's own console script.

### 1. Build the knowledge base index

```bash
voice-rag-agent ingest
```

```
Indexed 19 chunks from kb_docs -> var\kb_index
```

This embeds and indexes the eight real support articles in `kb_docs/`
(business hours, refunds, password reset, pricing, data export, security,
outages, sharing) for a fictional SaaS product, "Nimbus Cloud Storage."

### 2. Generate a real question as audio (offline TTS, no mic needed)

```bash
python -c "from voice_rag_agent.tts import synthesize; synthesize('How do I reset my password if I lost access to my email?', 'demo_question.wav')"
```

This is exactly how the test suite builds its `.wav` fixtures too: real
offline TTS, fed into the same STT the pipeline uses.

### 3. Run one full call turn: STT -> retrieval -> answer -> TTS

```bash
voice-rag-agent call demo_question.wav
```

Real output:

```
Call ID: 1
Caller said: 'How do I reset my password if I lost access to my email?'
Outcome: answered
Retrieved source chunk IDs: [8, 9, 10]
Agent response: According to our Password Reset article: Nimbus Cloud Storage - Password Reset and Account Access

To reset your password, go to the Nimbus login page and click "Forgot
password." Enter the email address on your account and a reset link
will be sent within a few minutes. The reset link expires after 60
minutes; if it expires, request a new one.
Latency (end-of-speech -> response ready): 9703.0 ms
TTS render time (not counted in the latency above): 313.0 ms
Response audio written to: var\audio_out\call1_turn1_response.wav
```

(One cosmetic note: the source article's title uses an em dash, which some
Windows console codepages render as a mangled character in terminal
output — the underlying text file and the synthesized audio are correct
UTF-8; only the terminal display of that one character is affected.)

The caller's real speech was transcribed correctly, three real chunks were
retrieved from the hybrid index, and the response text is the retrieved
passage **verbatim** — traceable to a real source, not model recall. Play
`var/audio_out/call1_turn1_response.wav` to hear the spoken answer.

### 4. No-match: ask something outside the knowledge base

```bash
python -c "from voice_rag_agent.tts import synthesize; synthesize('What is the weather like on Mars today?', 'demo_no_match.wav')"
voice-rag-agent call demo_no_match.wav
```

Real output:

```
Call ID: 3
Caller said: 'What is the weather like on Mars today?'
Outcome: no_match
Retrieved source chunk IDs: []
Agent response: I don't have information about that in our knowledge base. I don't want to guess, so let me connect you with a human agent who can help.
Latency (end-of-speech -> response ready): 9234.0 ms
```

Honest refusal, not a fabricated answer — the dense retriever's top
similarity score fell below `RETRIEVAL_CONFIDENCE_THRESHOLD` (0.30).

### 5. Deliberate interruption (barge-in)

```bash
python -c "from voice_rag_agent.tts import synthesize; synthesize('Wait, actually, never mind.', 'demo_interrupt.wav')"
voice-rag-agent call demo_question.wav --interrupt-audio demo_interrupt.wav --interrupt-offset-ms 700
```

Real output:

```
...
Interrupted: True
  playback stopped at: 1000 ms
  reaction latency: 300.0 ms
  false trigger suppressed: False
```

A real synthesized caller clip, arriving 700ms into the agent's (multi-
second) response, is detected via real RMS energy + a real STT confidence
check, and stops playback within 300ms — comfortably inside the project's
500ms latency budget.

### 6. Latency: cold start vs. steady state

The `call` CLI command starts a fresh process each time, so it pays the
one-time STT/embedding model load cost every call. A real deployed service
keeps models warm. Measuring both, in the same long-lived process:

```
turn 1 (cold - pays one-time model load): 9203 ms
turn 2 (warm): 594 ms
turn 3 (warm): 625 ms
```

**~600ms end-of-speech-to-response-ready in steady state** is the honest
number for this project's proof metric (spec section 14); the ~9s figures
shown in the single-shot CLI demos above are model-loading overhead, not
per-call inference cost.

### 7. Serve the FastAPI app

```bash
voice-rag-agent serve
```

Exposes `POST /voice/incoming`, `WebSocket /voice/{call_id}/stream`,
`POST /voice/{call_id}/turn`, `POST /voice/{call_id}/end`, and
`POST /answer` (the spec's `answer(transcript) -> {response_text,
source_ids, audio_stream}` contract, minus the raw audio bytes over JSON).

## Testing

```bash
./.venv/Scripts/python -m pytest -q
```

```
42 passed in ~25s
```

Every test uses **real generated audio** — synthesized via `pyttsx3` and
transcribed via the project's own `faster-whisper` wrapper, plus real
random-noise `.wav` files built with the standard library `wave` module —
never mocked STT/TTS output. Session-scoped fixtures in `tests/conftest.py`
build the audio clips and the KB index once and reuse them across the
suite, which is why 42 tests including several real model round trips
finish in under half a minute.

Coverage by area:
- `test_kb.py` — chunking, BM25 ranking, RRF fusion (incl. a determinism
  check), and a real end-to-end retrieval test confirming an in-domain
  query scores higher than an out-of-domain one.
- `test_stt.py` — confidence thresholds calibrated against real clean
  speech, real silence, and real noise fixtures.
- `test_tts.py` — synthesized audio is genuinely non-silent and playable;
  frame-slicing is contiguous.
- `test_answer.py` — the template provider never fabricates; `get_provider`
  never raises regardless of API key state.
- `test_db.py` — the `calls`/`call_turns` schema round-trips every field;
  `dropped` is distinct from `completed`.
- `test_bargein.py` — a genuine interruption is detected within budget;
  background noise is correctly suppressed as a false trigger.
- `test_pipeline.py` — full-loop tests for the grounded-answer, no-match,
  silence, unintelligible-audio, call-drop, and barge-in cases.
- `test_api.py` — the webhook, the internal `answer()` HTTP exposure, the
  turn endpoint, and a real WebSocket round trip with incremental partial
  transcripts.

## Edge cases handled (spec section 9 + task requirements)

| Edge case | Handling | Test |
|---|---|---|
| Silence / no speech | faster-whisper's VAD returns no segments; short-circuits before any retrieval call | `test_stt.py`, `test_pipeline.py` |
| Unintelligible audio | Distinguished from silence by whole-clip RMS energy — both fail STT confidence identically, but only real silence has near-zero energy | `test_stt.py`, `test_pipeline.py` |
| No relevant KB match | Dense cosine similarity below threshold -> explicit "I don't have that information," never fabricated | `test_pipeline.py`, `test_api.py` |
| Call drops mid-turn | `final_status` is `dropped`, distinct from `completed`; the WebSocket's `WebSocketDisconnect` handler sets it | `test_db.py`, `test_pipeline.py` |
| Background noise during playback | RMS energy alone isn't enough — a real STT confidence check gates the barge-in trigger, suppressing noise-only false positives | `test_bargein.py` |

## Data model

Matches spec section 6 exactly (`db.py`):

```sql
calls (id, start_time, end_time, final_status)
call_turns (call_id, turn_number, caller_transcript, agent_response,
            retrieved_source_ids, latency_end_of_speech_to_response_ms,
            interrupted)
```

`final_status`: `in_progress` | `completed` | `dropped`.
`call_turns.outcome` (an addition beyond the spec's literal columns, needed
to make the edge cases queryable): `answered` | `no_match` | `no_speech` |
`unintelligible`.

## Scope cuts / what's deferred

Documented honestly rather than silently skipped:

- **No real telephony provider.** No Twilio account was set up (the spec's
  own Risks section calls out telephony costs as a separate budget item).
  `/voice/incoming` and the WebSocket stream are shaped like a real
  provider's webhook/Media Streams API but nothing dials a phone.
- **Barge-in is timeline-simulated, not live-stream.** See "What's real vs
  simulated" above. The detection logic itself (RMS energy + STT
  confidence) is real and unit-tested; only the "two audio streams
  happening simultaneously" part is staged via offsets rather than an
  actual concurrent socket.
- **Streaming STT partials are re-transcribe-from-scratch, not a true
  incremental decoder.** Functionally correct (each partial reflects more
  audio and arrives before the turn ends) but not low-latency in the way a
  production streaming ASR API would be.
- **Single language (English), single retriever config.** Per the spec's
  explicit non-goals — no IVR/call routing, no multi-language support.
  Milestone M4's "run a test call script" is covered by the automated
  pytest suite rather than a separate manual script, since the automated
  version is both more thorough and reproducible on every run.
- **No reranking stage.** The sibling `ragbench` project supports a
  cross-encoder rerank step; this project sticks to RRF-fused hybrid
  retrieval, since the KB is small enough (19 chunks) that reranking
  wouldn't meaningfully change results, and simplicity was prioritized
  over gold-plating.

## License

MIT — see `LICENSE`. Author: Hamza Ouadid.
