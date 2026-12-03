# ==============================================================================
# 🎙️👁️⚡ SAARTHI LIVE OMNI-ENGINE (RENDER 5 — Mark 54.1 • 03 Dec 2026)
# Universal End-to-End 16-Provider Auto-Updating WebSocket Audio, Whisper STT, Vision & AGI Server
# Developed By: AR PATEL STUDIO & ARK PATEL STUDIO (Amit Patel — India)
#
# 🛡️ ZERO-DELETION PRODUCTION UPGRADE (100% Mark 54.0 Preserved + Universal Auto-Updater):
# 1. Preserves 100% original contracts:
#    - `GET/HEAD /` ("Supreme Mainframe is Online." + "WebSocket Audio Streaming API")
#    - `ConnectionManager` (`connect`, `disconnect`, `send_json`, `broadcast_json`, `manager`)
#    - `/ws/live_chat` (`heartbeat` -> `heartbeat_ack`, `init` -> `system`,
#      `audio_stream` -> `transcription_update` + `ai_response`, `text_command` -> `ai_response`).
# 2. Universal End-to-End Automatic LLM Auto-Updater (All 16 Global Operators):
#    - Supports GROQ, GEMINI, DEEPSEEK, OPENROUTER, OPENAI, ANTHROPIC, XAI_GROK, MISTRAL,
#      CEREBRAS, SAMBANOVA, NVIDIA_NIM, TOGETHER, FIREWORKS, COHERE, PERPLEXITY, HUGGINGFACE.
#    - Automatically discovers & ranks live Text, Vision, and STT models on boot, every 6h,
#      on failed-sync 5-min retry, and immediately on HTTP 400/404 model self-healing.
# 3. Smart Multi-Format Key Pool & Exact Sync Diagnostics:
#    - Parses comma, newline, space, and semicolon separated keys PLUS numbered env vars
#      (`GEMINI_API_KEY_1..10`, `GROQ_API_KEY_1..10`, etc.) so single key works now and keys
#      2, 3, 4, 5 scale automatically with zero code edits.
#    - Multi-key Pendulum retry during live discovery + redacted HTTP error logs + `/health`
#      `sync_status` telemetry (detects HTTP 403 Android-restricted keys immediately).
# 4. Non-Blocking Cancellable Turn Tasks (`abort_generation`), Dual Peak+RMS Silence Gate,
#    Hinglish `verbose_json` Whisper STT + Hindi Drift Rescue, & GA-First Gemini 2.5 Flash.
# ==============================================================================

import os
import re
import io
import hmac
import json
import math
import time
import wave
import struct
import base64
import logging
import asyncio
import datetime
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

try:
    from groq import AsyncGroq
except ImportError:
    AsyncGroq = None

# ==============================================================================
# 🪵 LOGGING & ENVIRONMENT SETUP (Zero-Leak Production Hygiene)
# ==============================================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("JarvisOmniServer")

# Silence verbose outbound HTTP loggers so Render logs stay clean and secret-free
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

load_dotenv()

START_TIME = time.time()

# Multi-Env Auth Keys (100% Synced with Render 1, 2, 3, 4 & Android)
VALID_AUTH_KEYS: List[str] = [
    k for k in dict.fromkeys((
        (os.getenv("SAARTHI_API_KEY") or "").strip(),
        (os.getenv("ROUTER_API_KEY") or "").strip(),
        (os.getenv("SAARTHI_SERVER_KEY") or "").strip(),
    ))
    if k
]
AUTH_ENABLED = bool(VALID_AUTH_KEYS)

VECTOR_SERVER_URL = (os.getenv("VECTOR_SERVER_URL") or "").strip().rstrip("/")
SAARTHI_CORE_URL = (os.getenv("SAARTHI_CORE_URL") or "").strip().rstrip("/")

# Real-Time Audio / Dual Peak+RMS VAD / Vision Tuning Constants
VAD_AMPLITUDE_THRESHOLD = int(os.getenv("VAD_AMPLITUDE_THRESHOLD", "1500"))
VAD_RMS_THRESHOLD = float(os.getenv("VAD_RMS_THRESHOLD", "240.0"))
VAD_MIN_SPEECH_CHUNKS = int(os.getenv("VAD_MIN_SPEECH_CHUNKS", "2"))
VAD_SILENCE_SEC = float(os.getenv("VAD_SILENCE_SEC", "1.5"))
VAD_SAMPLE_RATE = int(os.getenv("VAD_SAMPLE_RATE", "16000"))
VAD_MIN_AUDIO_BYTES = VAD_SAMPLE_RATE  # ~0.5s of 16-bit mono PCM
VAD_MAX_AUDIO_BYTES = VAD_SAMPLE_RATE * 2 * 20  # 20s hard safety cap
LOCAL_ABORT_GRACE_SEC = float(os.getenv("LOCAL_ABORT_GRACE_SEC", "0.18"))
MAX_IMAGE_B64_CHARS = 6_000_000
LLM_CALL_TIMEOUT = 22.0

RATE_LIMIT_WINDOW = 60
RATE_LIMIT_MAX_REQUESTS = 60
RATE_LIMIT_EXEMPT_PATHS = {"/", "/health"}
_request_log = defaultdict(deque)

# Clean vocabulary-only Whisper conditioning (synced with Android WhisperEngine Mark 33.2)
WHISPER_VOCAB_PROMPT = (
    "Jarvis, Saarthi, Amit, photo khicho, photo capture karo, selfie lo, "
    "video recording shuru karo, voice recording shuru karo, recording band karo, "
    "camera kholo, torch on, torch off, mausam, location, address, avatar, "
    "WhatsApp, YouTube, reminder, alarm, Indore."
)

WHISPER_HALLUCINATIONS = {
    "thank you", "thank you.", "thank you!", "thank you very much", "thank you very much.",
    "thanks", "thanks.", "thanks for watching", "thanks for watching.", "thanks for watching!",
    "thank you for watching", "thank you for watching.",
    "subtitles by", "amara.org", "please subscribe", "like and subscribe", "subscribe",
    "you", "you.", "bye", "bye.", "okay", "okay.", "ok", "ok.", "uh", "um", "hmm", "mbc",
    "♪", "。", ".", "..", "...",
    "धन्यवाद", "धन्यवाद।", "सब्सक्राइब करें",
}

IMPLAUSIBLE_STT_LANGUAGES = {
    "korean", "spanish", "japanese", "chinese", "mandarin", "cantonese",
    "russian", "ukrainian", "arabic", "persian", "urdu", "turkish",
    "french", "german", "italian", "portuguese", "dutch", "polish",
    "vietnamese", "thai", "indonesian", "malay", "greek", "hebrew",
    "swedish", "norwegian", "danish", "finnish", "czech", "romanian",
    "hungarian", "catalan", "croatian", "serbian", "slovak", "bulgarian",
    "icelandic", "welsh", "latin", "nynorsk", "maori", "maltese",
    "shona", "somali", "faroese", "basque", "luxembourgish",
    "hawaiian", "yiddish", "tagalog", "afrikaans", "galician",
    "breton", "occitan", "swahili", "yoruba", "hausa", "javanese",
}


def _redact_secrets(text: str) -> str:
    """Masks accidental query keys, Bearer tokens, header keys, or DB URIs before logging."""
    cleaned = re.sub(r"([?&](?:key|api_key|token)=)[^&\s'\"]+", r"\1***", str(text or ""), flags=re.IGNORECASE)
    cleaned = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1***", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(x-goog-api-key['\":\s=]+)[A-Za-z0-9._\-]+", r"\1***", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(x-api-key['\":\s=]+)[A-Za-z0-9._\-]+", r"\1***", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(AIza[0-9A-Za-z_\-]{10})[0-9A-Za-z_\-]+", r"\1***", cleaned)
    cleaned = re.sub(r"://([^:/\s]+):([^@/\s]+)@", r"://\1:***@", cleaned)
    return cleaned


def _verify_token_constant_time(candidate: str) -> bool:
    if not AUTH_ENABLED:
        return True
    clean = (candidate or "").strip()
    if not clean:
        return False
    return any(hmac.compare_digest(clean, valid) for valid in VALID_AUTH_KEYS)


def _create_async_http_client() -> httpx.AsyncClient:
    try:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(LLM_CALL_TIMEOUT, connect=10.0),
            http2=True,
            follow_redirects=True,
            headers={"User-Agent": "Saarthi-Live-Omni-Engine/54.1"},
        )
    except Exception:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(LLM_CALL_TIMEOUT, connect=10.0),
            follow_redirects=True,
            headers={"User-Agent": "Saarthi-Live-Omni-Engine/54.1"},
        )


def _extract_json_object(raw_text: str) -> Optional[dict]:
    if not raw_text:
        return None
    decoder = json.JSONDecoder()
    idx, length = 0, len(raw_text)
    while idx < length:
        start = raw_text.find("{", idx)
        if start == -1:
            return None
        try:
            obj, _ = decoder.raw_decode(raw_text, start)
            if isinstance(obj, dict):
                return obj
            idx = start + 1
        except json.JSONDecodeError:
            idx = start + 1
    return None


def _sanitize_spoken_reply(raw_text: str) -> str:
    """Strips <think> blocks and markdown formatting so Android TTS speaks cleanly."""
    clean = re.sub(r"<think>[\s\S]*?</think>", "", str(raw_text or "")).strip()
    parsed = _extract_json_object(clean)
    if parsed and parsed.get("reply"):
        clean = str(parsed["reply"]).strip()
    clean = re.sub(r"[*_#`~]+", "", clean)
    return re.sub(r"\s+", " ", clean).strip()


def _is_foreign_script_noise(text: str) -> bool:
    """Detects Hangul, CJK, Kana, Cyrillic, Arabic/Urdu, Thai, Greek, Hebrew, or Spanish inverted punctuation."""
    if not text:
        return False
    if "¿" in text or "¡" in text:
        return True
    for ch in text:
        cp = ord(ch)
        if (
            (0x1100 <= cp <= 0x11FF)      # Hangul Jamo
            or (0x3130 <= cp <= 0x318F)   # Hangul Compatibility Jamo
            or (0xAC00 <= cp <= 0xD7AF)   # Hangul Syllables (Korean)
            or (0x3040 <= cp <= 0x30FF)   # Hiragana / Katakana
            or (0x4E00 <= cp <= 0x9FFF)   # CJK Unified Ideographs
            or (0x0400 <= cp <= 0x04FF)   # Cyrillic
            or (0x0600 <= cp <= 0x06FF)   # Arabic / Urdu / Persian
            or (0x0750 <= cp <= 0x077F)   # Arabic Supplement
            or (0xFB50 <= cp <= 0xFDFF)   # Arabic Presentation Forms-A
            or (0xFE70 <= cp <= 0xFEFF)   # Arabic Presentation Forms-B
            or (0x0E00 <= cp <= 0x0E7F)   # Thai
            or (0x0370 <= cp <= 0x03FF)   # Greek
            or (0x0590 <= cp <= 0x05FF)   # Hebrew
        ):
            return True
    return False


def _is_verbose_silence_hallucination(segments: Optional[List[Any]], raw_text: str) -> bool:
    """Filters known Whisper silence phrases and high no_speech_prob / low avg_logprob artifacts."""
    trimmed = (raw_text or "").strip()
    if len(trimmed) <= 1:
        return True
    low = trimmed.lower()
    stripped = low.rstrip(".!?, ")
    if low in WHISPER_HALLUCINATIONS or stripped in WHISPER_HALLUCINATIONS:
        return True

    if not segments:
        return False

    no_speech_vals: List[float] = []
    logprob_vals: List[float] = []
    for seg in segments:
        if isinstance(seg, dict):
            nsp = seg.get("no_speech_prob")
            alp = seg.get("avg_logprob")
        else:
            nsp = getattr(seg, "no_speech_prob", None)
            alp = getattr(seg, "avg_logprob", None)
        if nsp is not None:
            no_speech_vals.append(float(nsp))
        if alp is not None:
            logprob_vals.append(float(alp))

    if not no_speech_vals:
        return False

    avg_no_speech = sum(no_speech_vals) / len(no_speech_vals)
    avg_logprob = (sum(logprob_vals) / len(logprob_vals)) if logprob_vals else 0.0

    if avg_no_speech >= 0.78 and len(low) <= 32:
        return True
    if logprob_vals and avg_no_speech >= 0.58 and avg_logprob <= -1.35:
        return True
    return False


def _sanitize_transcript(raw_text: str) -> str:
    """Drops residual foreign-script/prompt-echo hallucinations and normalizes common Hinglish slips."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return ""
    if _is_foreign_script_noise(cleaned):
        return ""
    if cleaned.lower() == WHISPER_VOCAB_PROMPT.lower():
        return ""

    low = cleaned.lower()
    stripped = low.rstrip(".!?, ")
    if (
        len(stripped) <= 1
        or low in WHISPER_HALLUCINATIONS
        or stripped in WHISPER_HALLUCINATIONS
        or "audio ko exactly" in low
        or "transcribe karo" in low
    ):
        return ""

    cleaned = re.sub(r"(?i)\bopen\s+aftar\b", "Open avatar", cleaned)
    cleaned = re.sub(r"(?i)\bactivate\s+life\s+avatar\b", "Activate live avatar", cleaned)
    cleaned = re.sub(r"(?i)\bdeactivate\s+life\s+avatar\b", "Deactivate live avatar", cleaned)
    cleaned = re.sub(r"(?i)\blocation\s+trek\b", "location track", cleaned)
    cleaned = re.sub(r"(?i)\bmoosem\b", "mausam", cleaned)
    cleaned = re.sub(r"(?i)\b(?:photo|foto)\s+(?:kecho|khecho|kicho|kheech|kech)\b", "photo khicho", cleaned)
    cleaned = re.sub(r"(?i)\bphoto\s+capture\s+करो\b", "photo capture karo", cleaned)
    cleaned = re.sub(r"(?i)\bvideo\s+record(?:ing)?\s+करो\b", "video recording shuru karo", cleaned)
    cleaned = re.sub(r"(?i)\bvoice\s+record(?:ing)?\s+करो\b", "voice recording shuru karo", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


# ==============================================================================
# 🧠🎙️👁️ UNIVERSAL 16-PROVIDER SELF-HEALING LIVE OMNI ORCHESTRATOR (Mark 54.1)
# - Whisper STT Failover (Groq Whisper Turbo / v3 -> OpenAI Whisper) + Auto-Heal
# - 16-Provider Async Text & Dual-View Vision Auto-Discovery + GA-First Gemini 2.5 Flash
# - Comma/Newline/Space + Numbered Env Key Pool (`_KEY_1..10`) + Exact Sync Telemetry
# ==============================================================================
class LiveOmniOrchestrator:
    AUTO_SYNC_TTL_SEC = 6 * 60 * 60
    FAILED_SYNC_RETRY_SEC = 5 * 60
    HEAL_COOLDOWN_SEC = 60
    SHORT_RPM_COOLDOWN_SEC = 120
    DAILY_QUOTA_COOLDOWN_SEC = 25 * 60
    BROKEN_MODEL_TTL_SEC = 60 * 60
    OVERLOADED_503_TTL_SEC = 5 * 60

    DECOMMISSIONED_MODELS = {
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "qwen/qwen3.6-27b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "gemma2-9b-it",
        "llama-3.2-11b-vision-preview",
        "llama-3.2-90b-vision-preview",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
        "deepseek-v4-flash",
        "deepseek-chat",
        "deepseek-reasoner",
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-1.0-pro",
        "gemini-pro-vision",
        "claude-3-7-sonnet-latest",
        "claude-3-5-sonnet-latest",
        "claude-3-5-haiku-latest",
        "claude-3-opus-latest",
        "pixtral-large-latest",
        "pixtral-large-2411",
        "mistral-medium-latest",
    }

    DEPRIORITIZED_GEMINI_TOKENS = (
        "argon", "carbon", "neon", "hydrogen",
        "gemini-4", "gemini-3.8", "gemini-3.6",
        "exp", "experimental", "thinking-exp",
    )

    NON_CHAT_KEYWORDS = (
        "embedding", "embed", "whisper", "tts", "audio", "speech", "transcribe",
        "orpheus", "canopylabs", "playai", "kokoro", "prompt-guard", "safeguard",
        "dall-e", "imagen", "veo", "flux", "stable-diffusion", "moderation",
        "guard", "rerank", "bge-", "aqa", "bison", "gecko", "text-bison",
        "davinci", "babbage", "curie", "ada", "realtime", "sora", "lyria",
        "allam-2-7b", ":batch",
    )

    # All 16 Global Operators (100% Parity with Android LLMOrchestratorEngine Mark 31.9)
    PROVIDER_SPECS: List[Dict[str, Any]] = [
        {
            "id": "GROQ",
            "env_keys": ("GROQ_API_KEYS", "GROQ_API_KEY"),
            "numbered_prefixes": ("GROQ_API_KEY",),
            "chat_url": "https://api.groq.com/openai/v1/chat/completions",
            "discovery_url": "https://api.groq.com/openai/v1/models",
            "auth_type": "BEARER",
            "default_text": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b", "qwen/qwen3-32b"],
            "default_vision": ["qwen/qwen3.8-27b"],
            "default_stt": ["whisper-large-v3-turbo", "whisper-large-v3"],
        },
        {
            "id": "GEMINI",
            "env_keys": ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEYS", "GOOGLE_API_KEY"),
            "numbered_prefixes": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            "chat_url": "https://generativelanguage.googleapis.com/v1beta/models",
            "discovery_url": "https://generativelanguage.googleapis.com/v1beta/models",
            "auth_type": "GEMINI_HEADER",
            "default_text": [
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-2.5-pro",
                "gemini-2.0-flash",
                "gemini-3.5-flash-lite",
            ],
            "default_vision": [
                "gemini-2.5-flash",
                "gemini-2.5-pro",
                "gemini-2.5-flash-lite",
                "gemini-2.0-flash",
            ],
            "default_stt": [],
        },
        {
            "id": "DEEPSEEK",
            "env_keys": ("DEEPSEEK_API_KEYS", "DEEPSEEK_API_KEY"),
            "numbered_prefixes": ("DEEPSEEK_API_KEY",),
            "chat_url": "https://api.deepseek.com/chat/completions",
            "discovery_url": "https://api.deepseek.com/models",
            "auth_type": "BEARER",
            "default_text": ["deepseek-flash", "deepseek-v4-pro"],
            "default_vision": ["deepseek-flash"],
            "default_stt": [],
        },
        {
            "id": "OPENROUTER",
            "env_keys": ("OPENROUTER_API_KEYS", "OPENROUTER_API_KEY"),
            "numbered_prefixes": ("OPENROUTER_API_KEY",),
            "chat_url": "https://openrouter.ai/api/v1/chat/completions",
            "discovery_url": "https://openrouter.ai/api/v1/models",
            "auth_type": "BEARER",
            "default_text": ["openrouter/auto", "google/gemini-2.5-flash", "deepseek/deepseek-flash", "openai/gpt-6.2-sol"],
            "default_vision": ["google/gemini-2.5-flash", "openai/gpt-6.2-sol"],
            "default_stt": [],
        },
        {
            "id": "OPENAI",
            "env_keys": ("OPENAI_API_KEYS", "OPENAI_API_KEY"),
            "numbered_prefixes": ("OPENAI_API_KEY",),
            "chat_url": "https://api.openai.com/v1/chat/completions",
            "discovery_url": "https://api.openai.com/v1/models",
            "auth_type": "BEARER",
            "default_text": ["gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "o4-mini"],
            "default_vision": ["gpt-6.2-sol", "gpt-6.1-terra"],
            "default_stt": ["whisper-1"],
        },
        {
            "id": "ANTHROPIC",
            "env_keys": ("ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY"),
            "numbered_prefixes": ("ANTHROPIC_API_KEY",),
            "chat_url": "https://api.anthropic.com/v1/messages",
            "discovery_url": "https://api.anthropic.com/v1/models",
            "auth_type": "ANTHROPIC_HEADER",
            "default_text": ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5", "claude-sonnet-4-20250514"],
            "default_vision": ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"],
            "default_stt": [],
        },
        {
            "id": "XAI_GROK",
            "env_keys": ("XAI_API_KEYS", "XAI_API_KEY", "GROK_API_KEYS", "GROK_API_KEY"),
            "numbered_prefixes": ("XAI_API_KEY", "GROK_API_KEY"),
            "chat_url": "https://api.x.ai/v1/chat/completions",
            "discovery_url": "https://api.x.ai/v1/models",
            "auth_type": "BEARER",
            "default_text": ["grok-4.7", "grok-4.5"],
            "default_vision": ["grok-4.7", "grok-4.5"],
            "default_stt": [],
        },
        {
            "id": "MISTRAL",
            "env_keys": ("MISTRAL_API_KEYS", "MISTRAL_API_KEY"),
            "numbered_prefixes": ("MISTRAL_API_KEY",),
            "chat_url": "https://api.mistral.ai/v1/chat/completions",
            "discovery_url": "https://api.mistral.ai/v1/models",
            "auth_type": "BEARER",
            "default_text": ["mistral-large-latest", "mistral-small-latest", "mistral-large-4", "codestral-latest"],
            "default_vision": ["mistral-large-latest", "mistral-small-latest", "mistral-large-4"],
            "default_stt": [],
        },
        {
            "id": "CEREBRAS",
            "env_keys": ("CEREBRAS_API_KEYS", "CEREBRAS_API_KEY"),
            "numbered_prefixes": ("CEREBRAS_API_KEY",),
            "chat_url": "https://api.cerebras.ai/v1/chat/completions",
            "discovery_url": "https://api.cerebras.ai/v1/models",
            "auth_type": "BEARER",
            "default_text": ["llama-3.3-70b", "llama3.1-8b", "qwen-3-32b"],
            "default_vision": [],
            "default_stt": [],
        },
        {
            "id": "SAMBANOVA",
            "env_keys": ("SAMBANOVA_API_KEYS", "SAMBANOVA_API_KEY"),
            "numbered_prefixes": ("SAMBANOVA_API_KEY",),
            "chat_url": "https://api.sambanova.ai/v1/chat/completions",
            "discovery_url": "https://api.sambanova.ai/v1/models",
            "auth_type": "BEARER",
            "default_text": ["Meta-Llama-3.3-70B-Instruct", "DeepSeek-R1", "Qwen2.5-72B-Instruct"],
            "default_vision": [],
            "default_stt": [],
        },
        {
            "id": "NVIDIA_NIM",
            "env_keys": ("NVIDIA_API_KEYS", "NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY"),
            "numbered_prefixes": ("NVIDIA_API_KEY",),
            "chat_url": "https://integrate.api.nvidia.com/v1/chat/completions",
            "discovery_url": "https://integrate.api.nvidia.com/v1/models",
            "auth_type": "BEARER",
            "default_text": ["meta/llama-3.3-70b-instruct", "deepseek-ai/deepseek-r1"],
            "default_vision": [],
            "default_stt": [],
        },
        {
            "id": "TOGETHER",
            "env_keys": ("TOGETHER_API_KEYS", "TOGETHER_API_KEY"),
            "numbered_prefixes": ("TOGETHER_API_KEY",),
            "chat_url": "https://api.together.xyz/v1/chat/completions",
            "discovery_url": "https://api.together.xyz/v1/models",
            "auth_type": "BEARER",
            "default_text": ["meta-llama/Llama-3.3-70B-Instruct-Turbo", "deepseek-ai/DeepSeek-R1", "Qwen/Qwen2.5-72B-Instruct-Turbo"],
            "default_vision": [],
            "default_stt": [],
        },
        {
            "id": "FIREWORKS",
            "env_keys": ("FIREWORKS_API_KEYS", "FIREWORKS_API_KEY"),
            "numbered_prefixes": ("FIREWORKS_API_KEY",),
            "chat_url": "https://api.fireworks.ai/inference/v1/chat/completions",
            "discovery_url": "https://api.fireworks.ai/inference/v1/models",
            "auth_type": "BEARER",
            "default_text": ["accounts/fireworks/models/llama-v3p3-70b-instruct", "accounts/fireworks/models/deepseek-r1"],
            "default_vision": [],
            "default_stt": [],
        },
        {
            "id": "COHERE",
            "env_keys": ("COHERE_API_KEYS", "COHERE_API_KEY"),
            "numbered_prefixes": ("COHERE_API_KEY",),
            "chat_url": "https://api.cohere.com/compatibility/v1/chat/completions",
            "discovery_url": "https://api.cohere.com/v2/models",
            "auth_type": "BEARER",
            "default_text": ["command-a-03-2025", "command-r-plus-08-2024", "command-r-08-2024"],
            "default_vision": [],
            "default_stt": [],
        },
        {
            "id": "PERPLEXITY",
            "env_keys": ("PERPLEXITY_API_KEYS", "PERPLEXITY_API_KEY"),
            "numbered_prefixes": ("PERPLEXITY_API_KEY",),
            "chat_url": "https://api.perplexity.ai/chat/completions",
            "discovery_url": "",
            "auth_type": "BEARER",
            "default_text": ["sonar-pro", "sonar", "sonar-reasoning-pro"],
            "default_vision": [],
            "default_stt": [],
        },
        {
            "id": "HUGGINGFACE",
            "env_keys": ("HUGGINGFACE_API_KEYS", "HUGGINGFACE_API_KEY", "HF_TOKEN", "HF_API_KEY"),
            "numbered_prefixes": ("HUGGINGFACE_API_KEY", "HF_TOKEN"),
            "chat_url": "https://api-inference.huggingface.co/models",
            "discovery_url": "https://huggingface.co/api/models?pipeline_tag=text-generation&inference=warm&sort=downloads&direction=-1&limit=15",
            "auth_type": "BEARER",
            "default_text": ["Qwen/Qwen2.5-72B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"],
            "default_vision": [],
            "default_stt": [],
        },
    ]

    def __init__(self):
        self.specs_by_id = {s["id"]: s for s in self.PROVIDER_SPECS}
        self.api_keys: Dict[str, List[str]] = {}
        self.key_index: Dict[str, int] = defaultdict(int)
        self.key_dir: Dict[str, int] = defaultdict(lambda: 1)
        self.key_cooldown_until: Dict[str, float] = {}
        self.billing_dead_keys: set = set()
        self.models_catalog: Dict[str, List[str]] = {}
        self.permanently_dead_models: set = set()
        self.temp_broken_until: Dict[str, float] = {}
        self.last_heal_sync: Dict[str, float] = {}
        self.last_sync_status: Dict[str, Dict[str, Any]] = {}
        self.last_global_sync: float = 0.0
        self.last_failed_retry: float = 0.0
        self.sync_lock = asyncio.Lock()
        self.http_client: Optional[httpx.AsyncClient] = None
        self._bg_tasks: Set[asyncio.Task] = set()
        self._load_keys_and_seeds()

    @staticmethod
    def _is_placeholder(key: str) -> bool:
        k = (key or "").strip()
        if len(k) < 8:
            return True
        u = k.upper()
        return u.startswith("PASTE_") or u.startswith("YOUR_") or "_HERE" in u

    @classmethod
    def _parse_key_tokens(cls, raw_value: str) -> List[str]:
        """Splits keys across commas, newlines, semicolons, or whitespace cleanly."""
        if not raw_value:
            return []
        tokens: List[str] = []
        for part in re.split(r"[\s,;]+", raw_value.strip()):
            clean = part.strip().strip('"').strip("'")
            if clean and not cls._is_placeholder(clean) and clean not in tokens:
                tokens.append(clean)
        return tokens

    def _load_keys_and_seeds(self):
        for spec in self.PROVIDER_SPECS:
            pid = spec["id"]
            collected: List[str] = []

            # 1. Primary comma/newline/space separated env vars (e.g., GEMINI_API_KEYS, GEMINI_API_KEY)
            for env_name in spec["env_keys"]:
                for token in self._parse_key_tokens(os.getenv(env_name, "")):
                    if token not in collected:
                        collected.append(token)

            # 2. Automatic numbered slots (e.g., GEMINI_API_KEY_1 .. GEMINI_API_KEY_10) for easy Render scaling
            for prefix in spec.get("numbered_prefixes", ()):
                for idx in range(1, 11):
                    for token in self._parse_key_tokens(os.getenv(f"{prefix}_{idx}", "")):
                        if token not in collected:
                            collected.append(token)

            self.api_keys[pid] = collected
            self.models_catalog[f"{pid}_TEXT"] = list(spec["default_text"])
            if spec["default_vision"]:
                self.models_catalog[f"{pid}_VISION"] = list(spec["default_vision"])
            if spec["default_stt"]:
                self.models_catalog[f"{pid}_STT"] = list(spec["default_stt"])

    def _ensure_http(self) -> httpx.AsyncClient:
        if self.http_client is None or self.http_client.is_closed:
            self.http_client = _create_async_http_client()
        return self.http_client

    async def close(self):
        for task in list(self._bg_tasks):
            task.cancel()
        self._bg_tasks.clear()
        if self.http_client is not None and not self.http_client.is_closed:
            await self.http_client.aclose()

    def maybe_trigger_background_sync(self):
        """Triggers non-blocking live model sync if catalog is stale or an active provider failed sync > 5m ago."""
        now = time.time()
        is_global_stale = (now - self.last_global_sync) >= self.AUTO_SYNC_TTL_SEC
        has_failed_active = any(
            self.get_usable_keys(s["id"])
            and s.get("discovery_url")
            and self.last_sync_status.get(s["id"], {}).get("status") != "LIVE_SYNCED"
            for s in self.PROVIDER_SPECS
        )
        should_retry_failed = has_failed_active and (now - self.last_failed_retry) >= self.FAILED_SYNC_RETRY_SEC

        if not is_global_stale and not should_retry_failed:
            return
        if self.sync_lock.locked():
            return

        if should_retry_failed:
            self.last_failed_retry = now

        task = asyncio.create_task(self.sync_all_live(force=True))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def get_usable_keys(self, pid: str) -> List[str]:
        return [k for k in self.api_keys.get(pid, []) if f"{pid}::{k}" not in self.billing_dead_keys]

    def _step_pendulum(self, pos: int, direction: int, size: int) -> Tuple[int, int]:
        if size <= 1:
            return 0, 1
        nxt = pos + direction
        ndir = direction
        if nxt >= size:
            nxt, ndir = max(0, size - 2), -1
        elif nxt < 0:
            nxt, ndir = min(size - 1, 1), 1
        return nxt, ndir

    def get_current_key(self, pid: str) -> str:
        usable = self.get_usable_keys(pid)
        if not usable:
            return ""
        now = time.time()
        pos = self.key_index[pid] % len(usable)
        direction = self.key_dir[pid]
        for _ in range(len(usable) * 2):
            cand = usable[pos]
            until = self.key_cooldown_until.get(f"{pid}::{cand}", 0.0)
            if now >= until:
                self.key_cooldown_until.pop(f"{pid}::{cand}", None)
                self.key_index[pid] = pos
                self.key_dir[pid] = direction
                return cand
            pos, direction = self._step_pendulum(pos, direction, len(usable))
        soonest = min(range(len(usable)), key=lambda i: self.key_cooldown_until.get(f"{pid}::{usable[i]}", 0.0))
        self.key_index[pid] = soonest
        return usable[soonest]

    def _cycle_key(self, pid: str):
        usable = self.get_usable_keys(pid)
        if len(usable) <= 1:
            self.key_index[pid] = 0
            return
        pos = self.key_index[pid] % len(usable)
        direction = self.key_dir[pid]
        pos, direction = self._step_pendulum(pos, direction, len(usable))
        self.key_index[pid] = pos
        self.key_dir[pid] = direction

    @staticmethod
    def _is_billing_error(code: int, text: str) -> bool:
        if code == 402:
            return True
        if code == 429:
            return False
        low = (text or "").lower()
        return any(k in low for k in (
            "payment required", "insufficient balance", "credit balance is too low",
            "out of credits", "billing_not_active", "account_deactivated"
        ))

    @staticmethod
    def _is_quota_or_auth(code: int, text: str) -> bool:
        if code in (401, 402, 403, 429):
            return True
        low = (text or "").lower()
        return any(k in low for k in ("resource_exhausted", "rate_limit", "quota", "api_key_invalid", "invalid api key"))

    @staticmethod
    def _is_model_deprecated_or_404(code: int, text: str) -> bool:
        if code == 404:
            return True
        low = (text or "").lower()
        return any(k in low for k in ("decommissioned", "deprecated", "model_not_found", "does not exist", "not found for api"))

    def _is_model_failure(self, code: int, text: str) -> bool:
        if self._is_model_deprecated_or_404(code, text):
            return True
        low = (text or "").lower()
        return ("model" in low and code in (400, 403)) or any(k in low for k in (
            "unsupported model", "invalid model", "model is not supported", "limit: 0"
        ))

    @classmethod
    def _score_gemini(cls, model_id: str, for_vision: bool = False) -> int:
        """Deterministic GA-First Gemini scorer matching Android LLMOrchestratorEngine Mark 31.9."""
        low = model_id.lower().removeprefix("models/")
        if any(tok in low for tok in cls.DEPRIORITIZED_GEMINI_TOKENS):
            return -500
        if low == "gemini-2.5-flash":
            return 1000
        if low.startswith("gemini-2.5-flash-lite"):
            return 920 if for_vision else 960
        if low.startswith("gemini-2.5-flash") and "preview" not in low:
            return 940
        if low == "gemini-2.5-pro":
            return 950 if for_vision else 910
        if low == "gemini-2.0-flash":
            return 880
        if low.startswith("gemini-2.0-flash-lite"):
            return 840
        if low.startswith("gemini-2.5"):
            return 800
        if low.startswith("gemini-2.0"):
            return 750
        if "flash" in low and "preview" not in low:
            return 650
        if "pro" in low and "preview" not in low:
            return 600
        if "preview" in low:
            return 200
        return 100

    @staticmethod
    def _score_generic(model_id: str) -> int:
        low = model_id.lower()
        score = 0
        if "gpt-oss-120b" in low:
            score += 860
        elif "gpt-oss-20b" in low:
            score += 780
        if "deepseek-flash" in low:
            score += 920
        elif "deepseek-v4-pro" in low:
            score += 890
        m = re.search(r"(?:gpt|llama|claude|grok|qwen|mistral|command|deepseek|o)[-\s_v]*(\d+)(?:[.p-](\d+))?", low)
        if m:
            score += min(int(m.group(1)), 20) * 200 + min(int(m.group(2) or 0), 9) * 25
        if any(t in low for t in ("sol", "terra", "astra", "luna")):
            score += 85
        if any(t in low for t in ("sonnet", "opus", "fable", "pro", "large")):
            score += 60
        if any(t in low for t in ("preview", "exp")):
            score -= 15
        return score

    def _is_vision_model(self, pid: str, mid: str, raw_obj: Optional[dict]) -> bool:
        low = mid.lower()
        if low in self.DECOMMISSIONED_MODELS or any(kw in low for kw in self.NON_CHAT_KEYWORDS) or "gpt-oss" in low:
            return False
        if raw_obj:
            blob = json.dumps({
                "modalities": raw_obj.get("modalities"),
                "input_modalities": raw_obj.get("input_modalities"),
                "capabilities": raw_obj.get("capabilities"),
                "architecture": raw_obj.get("architecture"),
            }).lower()
            if "image" in blob or '"vision": true' in blob or '"vision":true' in blob:
                return True
        if any(t in low for t in ("vision", "-vl", "vl-", "llava", "pixtral", "muse-spark")):
            return True
        if pid == "GROQ":
            return bool(re.search(r"qwen3\.(?:[89]|\d{2})|qwen[4-9]|llama-[5-9]", low))
        if pid == "OPENAI":
            return bool(re.search(r"gpt-[5-9]|gpt-4o|gpt-4\.1|omni", low))
        if pid == "ANTHROPIC":
            return bool(re.search(r"claude-(?:sonnet|opus|haiku|fable)-[4-9]", low))
        if pid == "XAI_GROK":
            return bool(re.search(r"grok-[4-9]", low))
        if pid == "MISTRAL":
            return bool(re.search(r"mistral-(?:large|small)-(?:[4-9]|26|latest)", low))
        if pid == "DEEPSEEK":
            return "deepseek-flash" in low or bool(re.search(r"deepseek-v[4-9]", low))
        if pid == "OPENROUTER":
            return bool(re.search(r"gpt-[5-9]|gemini-[2-9]|claude-.*-[4-9]|deepseek-flash", low))
        return False

    def get_healthy_models(self, category: str) -> List[str]:
        now = time.time()
        healthy = []
        for m in self.models_catalog.get(category, []):
            low = m.lower()
            if low in self.DECOMMISSIONED_MODELS or f"{category.lower()}::{low}" in self.permanently_dead_models:
                continue
            until = self.temp_broken_until.get(f"{category}::{m}", 0.0)
            if until and now < until:
                continue
            if until:
                self.temp_broken_until.pop(f"{category}::{m}", None)
            healthy.append(m)
        return healthy

    @staticmethod
    def _extract_error_snippet(body: str) -> str:
        try:
            obj = json.loads(body)
            if isinstance(obj, dict):
                err = obj.get("error")
                if isinstance(err, dict) and err.get("message"):
                    return _redact_secrets(str(err["message"]))[:160]
                if isinstance(err, str):
                    return _redact_secrets(err)[:160]
                if obj.get("message"):
                    return _redact_secrets(str(obj["message"]))[:160]
        except Exception:
            pass
        return _redact_secrets((body or "").replace("\n", " "))[:160]

    @staticmethod
    def _build_sync_hint(pid: str, code: int, snippet: str) -> str:
        low = snippet.lower()
        if pid == "GEMINI":
            if code == 403 or "blocked" in low or "android" in low or "referrer" in low:
                return "Gemini key par Google Cloud Console mein Android App Restriction hata kar Server/None karein."
            if code == 400 or "api_key_invalid" in low or "api key not valid" in low:
                return "Render Environment mein GEMINI_API_KEYS ki key valid hai ya extra characters hain check karein."
            if code == 429:
                return "Gemini key rate-limited hai; keys 2-5 add karne par auto-rotate hoga."
        if code in (401, 403):
            return f"{pid} API key unauthorized/restricted (HTTP {code})."
        return f"{pid} discovery failed (HTTP {code})."

    async def sync_provider_live(self, pid: str, override_key: Optional[str] = None) -> Dict[str, int]:
        spec = self.specs_by_id.get(pid)
        if not spec:
            return {}
        if not spec.get("discovery_url"):
            if self.get_usable_keys(pid):
                self.last_sync_status[pid] = {
                    "status": "STATIC_CATALOG",
                    "http_code": 200,
                    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
            return {}

        candidate_keys = [override_key] if override_key else list(self.get_usable_keys(pid))
        if not candidate_keys:
            return {}

        parsed: Any = None
        last_code = 0
        last_snippet = ""

        for key in candidate_keys:
            if not key:
                continue
            url = spec["discovery_url"]
            headers: Dict[str, str] = {}
            if spec["auth_type"] in ("GEMINI_HEADER", "GEMINI_QUERY"):
                headers["x-goog-api-key"] = key
            elif spec["auth_type"] == "ANTHROPIC_HEADER":
                headers["x-api-key"] = key
                headers["anthropic-version"] = "2023-06-01"
            else:
                headers["Authorization"] = f"Bearer {key}"

            try:
                resp = await self._ensure_http().get(url, headers=headers, timeout=12.0)
                if 200 <= resp.status_code < 300:
                    parsed = resp.json()
                    last_code = resp.status_code
                    break
                last_code = resp.status_code
                body = resp.text or ""
                last_snippet = self._extract_error_snippet(body)
                if self._is_billing_error(last_code, body):
                    self.billing_dead_keys.add(f"{pid}::{key}")
                    self._cycle_key(pid)
                elif self._is_quota_or_auth(last_code, body):
                    self.key_cooldown_until[f"{pid}::{key}"] = time.time() + self.SHORT_RPM_COOLDOWN_SEC
                    self._cycle_key(pid)
                logger.warning(
                    f"⚠️ [OMNI-WS AUTO-SYNC] {pid} `/models` failed (HTTP {last_code}) with key ...{key[-4:]}: {last_snippet}"
                )
            except Exception as exc:
                last_code = 0
                last_snippet = _redact_secrets(str(exc))[:160]
                logger.warning(f"⚠️ [OMNI-WS AUTO-SYNC] {pid} network error: {last_snippet}")

        if parsed is None:
            hint = self._build_sync_hint(pid, last_code, last_snippet)
            self.last_sync_status[pid] = {
                "status": "SYNC_FAILED_USING_SEEDS",
                "http_code": last_code,
                "error": last_snippet,
                "hint": hint,
                "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            logger.warning(f"🔎 [SYNC DIAGNOSTIC] {pid}: {hint}")
            return {}

        disc_text: List[str] = []
        disc_vision: List[str] = []
        disc_stt: List[str] = []

        if pid == "GEMINI" and isinstance(parsed, dict):
            cands = []
            for obj in parsed.get("models", []):
                if not isinstance(obj, dict):
                    continue
                name = str(obj.get("name", "")).removeprefix("models/").strip()
                low = name.lower()
                if not low.startswith("gemini-") or low in self.DECOMMISSIONED_MODELS:
                    continue
                if any(kw in low for kw in self.NON_CHAT_KEYWORDS):
                    continue
                if any(skip in low for skip in ("-001", "exp-0", "tuning")):
                    continue
                if "generateContent" in (obj.get("supportedGenerationMethods") or []):
                    cands.append(name)
            distinct_cands = list(dict.fromkeys(cands))
            disc_text = sorted(distinct_cands, key=lambda m: self._score_gemini(m, for_vision=False), reverse=True)[:15]
            disc_vision = sorted(
                [m for m in distinct_cands if "thinking" not in m.lower()],
                key=lambda m: self._score_gemini(m, for_vision=True),
                reverse=True,
            )[:12]
        elif pid == "OPENROUTER" and isinstance(parsed, dict):
            free_m, prem_m, vis_m = [], [], []
            for obj in parsed.get("data", []):
                if not isinstance(obj, dict):
                    continue
                mid = str(obj.get("id", "")).strip()
                low = mid.lower()
                if not mid or low in self.DECOMMISSIONED_MODELS or any(kw in low for kw in self.NON_CHAT_KEYWORDS):
                    continue
                if self._is_vision_model(pid, mid, obj):
                    vis_m.append(mid)
                if low.endswith(":free"):
                    free_m.append(mid)
                elif any(t in low for t in ("gemini", "gpt-", "deepseek", "claude", "grok")):
                    prem_m.append(mid)
            disc_text = (
                ["openrouter/auto"]
                + sorted(dict.fromkeys(free_m), key=self._score_generic, reverse=True)[:6]
                + sorted(dict.fromkeys(prem_m), key=self._score_generic, reverse=True)[:6]
            )
            disc_vision = sorted(dict.fromkeys(vis_m), key=self._score_generic, reverse=True)[:8]
        elif pid == "HUGGINGFACE" and isinstance(parsed, list):
            for obj in parsed:
                if not isinstance(obj, dict):
                    continue
                mid = str(obj.get("id") or obj.get("modelId") or "").strip()
                low = mid.lower()
                if not mid or any(kw in low for kw in self.NON_CHAT_KEYWORDS):
                    continue
                if any(t in low for t in ("instruct", "chat", "qwen", "llama", "mistral")):
                    disc_text.append(mid)
            disc_text = list(dict.fromkeys(disc_text))[:12]
        else:
            arr = parsed if isinstance(parsed, list) else (
                parsed.get("data") or parsed.get("models") or []
                if isinstance(parsed, dict) else []
            )
            cands, raw_map = [], {}
            for obj in arr:
                if not isinstance(obj, dict) or obj.get("active") is False:
                    continue
                mid = str(obj.get("id") or obj.get("name") or "").strip()
                low = mid.lower()
                if not mid or low in self.DECOMMISSIONED_MODELS:
                    continue
                if "whisper" in low:
                    disc_stt.append(mid)
                    continue
                if any(kw in low for kw in self.NON_CHAT_KEYWORDS):
                    continue
                if pid == "OPENAI" and not any(low.startswith(p) for p in ("gpt-", "o1", "o3", "o4", "o5", "o6")):
                    continue
                cands.append(mid)
                raw_map[mid] = obj
            ranked = sorted(dict.fromkeys(cands), key=self._score_generic, reverse=True)
            disc_text = ranked[:15]
            disc_vision = [m for m in ranked if self._is_vision_model(pid, m, raw_map.get(m))][:10]
            if disc_stt:
                disc_stt = sorted(dict.fromkeys(disc_stt), key=lambda x: (0 if "turbo" in x.lower() else 1, -len(x)))

        summary: Dict[str, int] = {}
        if disc_text:
            cat = f"{pid}_TEXT"
            for m in disc_text:
                self.permanently_dead_models.discard(f"{cat.lower()}::{m.lower()}")
            self.models_catalog[cat] = disc_text
            summary["text"] = len(disc_text)
            logger.info(f"🆕 [OMNI-WS AUTO-SYNC] {cat} ({len(disc_text)} LIVE) -> Top: {disc_text[:3]}")
        if disc_vision:
            cat = f"{pid}_VISION"
            for m in disc_vision:
                self.permanently_dead_models.discard(f"{cat.lower()}::{m.lower()}")
            self.models_catalog[cat] = disc_vision
            summary["vision"] = len(disc_vision)
        if disc_stt:
            cat = f"{pid}_STT"
            for m in disc_stt:
                self.permanently_dead_models.discard(f"{cat.lower()}::{m.lower()}")
            self.models_catalog[cat] = disc_stt
            summary["stt"] = len(disc_stt)

        self.last_sync_status[pid] = {
            "status": "LIVE_SYNCED",
            "http_code": last_code,
            "counts": summary,
            "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        return summary

    async def sync_all_live(self, force: bool = False) -> Dict[str, Any]:
        now = time.time()
        if not force and (now - self.last_global_sync) < self.AUTO_SYNC_TTL_SEC:
            return {}
        async with self.sync_lock:
            if not force and (time.time() - self.last_global_sync) < self.AUTO_SYNC_TTL_SEC:
                return {}
            summary: Dict[str, Any] = {}
            for spec in self.PROVIDER_SPECS:
                pid = spec["id"]
                if not self.get_usable_keys(pid):
                    continue
                res = await self.sync_provider_live(pid)
                if res:
                    summary[pid] = res
            self.last_global_sync = time.time()
            logger.info(f"✅ [OMNI-WS UNIVERSAL AUTO-UPDATER Mark 54.1] Active providers synced: {summary}")
            return summary

    async def _heal_model(self, pid: str, category: str, model_id: str, key: str, code: int, err_text: str):
        now = time.time()
        self.temp_broken_until[f"{category}::{model_id}"] = now + self.BROKEN_MODEL_TTL_SEC
        if self._is_model_deprecated_or_404(code, err_text):
            self.permanently_dead_models.add(f"{category.lower()}::{model_id.lower()}")
            self.models_catalog[category] = [m for m in self.models_catalog.get(category, []) if m.lower() != model_id.lower()]
        if (now - self.last_heal_sync.get(pid, 0.0)) >= self.HEAL_COOLDOWN_SEC:
            self.last_heal_sync[pid] = now
            await self.sync_provider_live(pid, override_key=key)

    # --------------------------------------------------------------------------
    # 🎙️ ASYNC WHISPER STT FAILOVER (verbose_json + Hinglish Prompt + Drift Rescue + Auto-Heal)
    # --------------------------------------------------------------------------
    @staticmethod
    def _extract_verbose_whisper_fields(res_obj: Any) -> Tuple[str, str, List[Any]]:
        if isinstance(res_obj, dict):
            return (
                str(res_obj.get("text") or "").strip(),
                str(res_obj.get("language") or "unknown").strip(),
                list(res_obj.get("segments") or []),
            )
        if hasattr(res_obj, "model_dump"):
            dumped = res_obj.model_dump()
            return (
                str(dumped.get("text") or "").strip(),
                str(dumped.get("language") or "unknown").strip(),
                list(dumped.get("segments") or []),
            )
        return (
            str(getattr(res_obj, "text", "") or "").strip(),
            str(getattr(res_obj, "language", "unknown") or "unknown").strip(),
            list(getattr(res_obj, "segments", None) or []),
        )

    async def transcribe_wav(
        self,
        wav_bytes: bytes,
        forced_language: Optional[str] = None,
    ) -> Tuple[str, str]:
        if not wav_bytes or len(wav_bytes) < 100:
            return "", "NONE"

        self.maybe_trigger_background_sync()

        for pid in ("GROQ", "OPENAI"):
            if not self.get_usable_keys(pid):
                continue
            category = f"{pid}_STT"
            models = self.get_healthy_models(category) or self.specs_by_id[pid]["default_stt"]
            for model_id in models[:2]:
                attempts = max(1, len(self.get_usable_keys(pid)))
                for _ in range(attempts):
                    key = self.get_current_key(pid)
                    if not key:
                        break
                    try:
                        raw_text = ""
                        detected_lang = "unknown"
                        segments: List[Any] = []

                        if pid == "GROQ" and AsyncGroq is not None:
                            create_kwargs: Dict[str, Any] = {
                                "file": ("audio.wav", wav_bytes, "audio/wav"),
                                "model": model_id,
                                "response_format": "verbose_json",
                                "temperature": 0.0,
                                "prompt": WHISPER_VOCAB_PROMPT,
                            }
                            if forced_language:
                                create_kwargs["language"] = forced_language

                            async with AsyncGroq(api_key=key) as groq_client:
                                res = await asyncio.wait_for(
                                    groq_client.audio.transcriptions.create(**create_kwargs),
                                    timeout=LLM_CALL_TIMEOUT,
                                )
                            raw_text, detected_lang, segments = self._extract_verbose_whisper_fields(res)
                        else:
                            # REST Multipart fallback (OpenAI Whisper or Groq HTTP fallback)
                            stt_url = (
                                "https://api.groq.com/openai/v1/audio/transcriptions"
                                if pid == "GROQ"
                                else "https://api.openai.com/v1/audio/transcriptions"
                            )
                            form_data: Dict[str, str] = {
                                "model": model_id,
                                "response_format": "verbose_json",
                                "temperature": "0",
                                "prompt": WHISPER_VOCAB_PROMPT,
                            }
                            if forced_language:
                                form_data["language"] = forced_language

                            resp = await self._ensure_http().post(
                                stt_url,
                                headers={"Authorization": f"Bearer {key}"},
                                data=form_data,
                                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                                timeout=LLM_CALL_TIMEOUT,
                            )
                            if 200 <= resp.status_code < 300:
                                raw_text, detected_lang, segments = self._extract_verbose_whisper_fields(resp.json())
                            else:
                                code, body = resp.status_code, resp.text or ""
                                if self._is_billing_error(code, body):
                                    self.billing_dead_keys.add(f"{pid}::{key}")
                                    self._cycle_key(pid)
                                    continue
                                if self._is_model_failure(code, body):
                                    await self._heal_model(pid, category, model_id, key, code, body)
                                    break
                                if self._is_quota_or_auth(code, body):
                                    self.key_cooldown_until[f"{pid}::{key}"] = time.time() + self.SHORT_RPM_COOLDOWN_SEC
                                    self._cycle_key(pid)
                                    continue
                                break

                        if not raw_text:
                            return "", "FILTERED_EMPTY"

                        # Guard 1: Foreign-language/script drift -> 1-shot Hindi rescue retry
                        lang_low = detected_lang.lower()
                        if forced_language is None and (
                            lang_low in IMPLAUSIBLE_STT_LANGUAGES or _is_foreign_script_noise(raw_text)
                        ):
                            logger.info(
                                f"🌐 [STT DRIFT RESCUE] Foreign drift (lang='{detected_lang}', text='{raw_text[:60]}') -> retrying with language='hi'"
                            )
                            return await self.transcribe_wav(wav_bytes, forced_language="hi")

                        # Guard 2: Drop silence hallucinations ("Thank you.", high no_speech_prob, residual foreign script)
                        if _is_verbose_silence_hallucination(segments, raw_text):
                            logger.info(f"🔇 [STT SILENCE DROPPED] Filtered hallucination: '{raw_text[:60]}' (lang={detected_lang})")
                            return "", "FILTERED_HALLUCINATION"

                        clean_text = _sanitize_transcript(raw_text)
                        if not clean_text:
                            logger.info(f"🔇 [STT SANITIZER DROPPED] Filtered noise: '{raw_text[:60]}' (lang={detected_lang})")
                            return "", "FILTERED_NOISE"

                        return clean_text, f"{pid}/{model_id}"
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        code = getattr(exc, "status_code", 0) or 0
                        err_text = _redact_secrets(str(exc))
                        logger.warning(f"⚠️ [{pid} STT] '{model_id}' failed ({code}): {err_text[:120]}")
                        if self._is_billing_error(code, err_text):
                            self.billing_dead_keys.add(f"{pid}::{key}")
                            self._cycle_key(pid)
                            continue
                        if self._is_model_failure(code, err_text):
                            await self._heal_model(pid, category, model_id, key, code, err_text)
                            break
                        if self._is_quota_or_auth(code, err_text):
                            self.key_cooldown_until[f"{pid}::{key}"] = time.time() + self.SHORT_RPM_COOLDOWN_SEC
                            self._cycle_key(pid)
                            continue
                        break
        return "", "NONE"

    # --------------------------------------------------------------------------
    # 🧠 UNIVERSAL 16-PROVIDER ASYNC TEXT & DUAL-VIEW VISION COMPLETION
    # --------------------------------------------------------------------------
    async def generate_response(
        self,
        user_prompt: str,
        system_prompt: str,
        history: Optional[List[dict]] = None,
        image_data_urls: Optional[List[str]] = None,
        max_tokens: int = 450,
        temperature: float = 0.65,
    ) -> Tuple[Optional[str], str, str]:
        self.maybe_trigger_background_sync()

        has_images = bool(image_data_urls)
        norm_imgs: List[str] = []
        if has_images:
            for raw in (image_data_urls or [])[:2]:
                clean = re.sub(r"\s+", "", raw or "").strip()
                if not clean or len(clean) > MAX_IMAGE_B64_CHARS:
                    continue
                if clean.startswith(("data:image", "http://", "https://")):
                    norm_imgs.append(clean)
                else:
                    norm_imgs.append(f"data:image/jpeg;base64,{clean}")
            has_images = bool(norm_imgs)

        base_msgs: List[dict] = [{"role": "system", "content": system_prompt}]
        for h in (history or [])[-10:]:
            role = h.get("role", "user")
            content = str(h.get("content", "")).strip()
            if content and role in ("user", "assistant"):
                base_msgs.append({"role": role, "content": content})

        for spec in self.PROVIDER_SPECS:
            pid = spec["id"]
            if not self.get_usable_keys(pid):
                continue
            category = f"{pid}_VISION" if has_images else f"{pid}_TEXT"
            models = self.get_healthy_models(category)
            if not models:
                continue

            for model_id in models[:3]:
                attempts = max(1, len(self.get_usable_keys(pid)))
                for _ in range(attempts):
                    key = self.get_current_key(pid)
                    if not key:
                        break
                    try:
                        # 1. Google Gemini REST Path (Official x-goog-api-key Header)
                        if pid == "GEMINI":
                            url = f"{spec['chat_url']}/{model_id}:generateContent"
                            headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
                            contents = [
                                {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                                for m in base_msgs if m["role"] != "system"
                            ]
                            user_parts: List[dict] = [{"text": user_prompt}]
                            for data_url in norm_imgs:
                                if not data_url.startswith(("http://", "https://")):
                                    raw_b64 = data_url.split("base64,", 1)[-1]
                                    user_parts.append({"inline_data": {"mime_type": "image/jpeg", "data": raw_b64}})
                            contents.append({"role": "user", "parts": user_parts})
                            payload: Dict[str, Any] = {
                                "systemInstruction": {"parts": [{"text": system_prompt}]},
                                "contents": contents,
                                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
                            }
                            resp = await self._ensure_http().post(url, headers=headers, json=payload)
                            if 200 <= resp.status_code < 300:
                                parsed = resp.json()
                                cands = parsed.get("candidates") or []
                                parts = (cands[0].get("content") or {}).get("parts") if cands else []
                                txt = str((parts or [{}])[0].get("text") or "").strip()
                                if txt:
                                    return txt, pid, model_id
                                break
                            code, body = resp.status_code, resp.text or ""

                        # 2. Anthropic Claude Native Messages Path (Text + Dual-View Vision)
                        elif pid == "ANTHROPIC":
                            headers = {
                                "x-api-key": key,
                                "anthropic-version": "2023-06-01",
                                "Content-Type": "application/json",
                            }
                            anth_msgs = [m for m in base_msgs if m["role"] != "system"]
                            if has_images:
                                blocks: List[dict] = []
                                for data_url in norm_imgs:
                                    if not data_url.startswith(("http://", "https://")):
                                        raw_b64 = data_url.split("base64,", 1)[-1]
                                        blocks.append({
                                            "type": "image",
                                            "source": {"type": "base64", "media_type": "image/jpeg", "data": raw_b64},
                                        })
                                blocks.append({"type": "text", "text": user_prompt})
                                anth_msgs.append({"role": "user", "content": blocks})
                            else:
                                anth_msgs.append({"role": "user", "content": user_prompt})
                            resp = await self._ensure_http().post(
                                spec["chat_url"],
                                headers=headers,
                                json={
                                    "model": model_id,
                                    "max_tokens": max_tokens,
                                    "temperature": temperature,
                                    "system": system_prompt,
                                    "messages": anth_msgs,
                                },
                            )
                            if 200 <= resp.status_code < 300:
                                content_arr = resp.json().get("content") or []
                                txt = str((content_arr[0].get("text") if content_arr else "") or "").strip()
                                if txt:
                                    return txt, pid, model_id
                                break
                            code, body = resp.status_code, resp.text or ""

                        # 3. HuggingFace Inference Path (Text-Only)
                        elif pid == "HUGGINGFACE":
                            url = f"{spec['chat_url']}/{model_id}"
                            combined = f"<s>[INST] System: {system_prompt}\nUser: {user_prompt} [/INST]"
                            resp = await self._ensure_http().post(
                                url,
                                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                                json={
                                    "inputs": combined,
                                    "parameters": {
                                        "max_new_tokens": max_tokens,
                                        "return_full_text": False,
                                        "temperature": temperature,
                                    },
                                },
                            )
                            if 200 <= resp.status_code < 300:
                                parsed_hf = resp.json()
                                txt = str((parsed_hf[0].get("generated_text") if isinstance(parsed_hf, list) and parsed_hf else "") or "").strip()
                                if txt:
                                    return txt, pid, model_id
                                break
                            code, body = resp.status_code, resp.text or ""

                        # 4. OpenAI-Compatible / AsyncGroq Universal Path (Groq, DeepSeek, OpenRouter, OpenAI, xAI, Mistral, Cerebras, SambaNova, Nvidia, Together, Fireworks, Cohere, Perplexity)
                        else:
                            if has_images:
                                blocks = [{"type": "text", "text": user_prompt}]
                                for img_u in norm_imgs:
                                    blocks.append({"type": "image_url", "image_url": {"url": img_u}})
                                req_msgs = base_msgs + [{"role": "user", "content": blocks}]
                            else:
                                req_msgs = base_msgs + [{"role": "user", "content": user_prompt}]

                            if pid == "GROQ" and AsyncGroq is not None:
                                async with AsyncGroq(api_key=key) as groq_client:
                                    resp_obj = await asyncio.wait_for(
                                        groq_client.chat.completions.create(
                                            model=model_id,
                                            messages=req_msgs,
                                            max_tokens=max_tokens,
                                            temperature=temperature,
                                        ),
                                        timeout=LLM_CALL_TIMEOUT,
                                    )
                                txt = (resp_obj.choices[0].message.content or "").strip()
                                if txt:
                                    return txt, pid, model_id
                                break

                            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                            if pid == "OPENROUTER":
                                headers["HTTP-Referer"] = "https://arpatelstudio.com"
                                headers["X-Title"] = "Saarthi-Live-Omni-Engine"
                            resp = await self._ensure_http().post(
                                spec["chat_url"],
                                headers=headers,
                                json={
                                    "model": model_id,
                                    "messages": req_msgs,
                                    "max_tokens": max_tokens,
                                    "temperature": temperature,
                                },
                            )
                            if 200 <= resp.status_code < 300:
                                choices = resp.json().get("choices") or []
                                txt = str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
                                if txt:
                                    return txt, pid, model_id
                                break
                            code, body = resp.status_code, resp.text or ""

                        if self._is_billing_error(code, body):
                            self.billing_dead_keys.add(f"{pid}::{key}")
                            self._cycle_key(pid)
                            continue
                        if self._is_model_failure(code, body):
                            await self._heal_model(pid, category, model_id, key, code, body)
                            break
                        if self._is_quota_or_auth(code, body):
                            is_daily = any(t in body.lower() for t in ("per day", "daily", "invalid api key", "api_key_invalid"))
                            self.key_cooldown_until[f"{pid}::{key}"] = time.time() + (
                                self.DAILY_QUOTA_COOLDOWN_SEC if is_daily else self.SHORT_RPM_COOLDOWN_SEC
                            )
                            self._cycle_key(pid)
                            continue
                        if code == 503:
                            self.temp_broken_until[f"{category}::{model_id}"] = time.time() + self.OVERLOADED_503_TTL_SEC
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        code = getattr(exc, "status_code", 0) or 0
                        err_text = _redact_secrets(str(exc))
                        logger.warning(f"⚠️ [{pid} {category}] '{model_id}' failed ({code}): {err_text[:120]}")
                        if self._is_billing_error(code, err_text):
                            self.billing_dead_keys.add(f"{pid}::{key}")
                            self._cycle_key(pid)
                            continue
                        if self._is_model_failure(code, err_text):
                            await self._heal_model(pid, category, model_id, key, code, err_text)
                            break
                        if self._is_quota_or_auth(code, err_text):
                            self.key_cooldown_until[f"{pid}::{key}"] = time.time() + self.SHORT_RPM_COOLDOWN_SEC
                            self._cycle_key(pid)
                            continue
                        if code == 503:
                            self.temp_broken_until[f"{category}::{model_id}"] = time.time() + self.OVERLOADED_503_TTL_SEC
                        break
        return None, "NONE", "NONE"

    async def lookup_vector_memory(self, query: str) -> str:
        """Optional fast semantic memory context fetch from Render 2 Vector Brain."""
        if not VECTOR_SERVER_URL or not query.strip():
            return ""
        try:
            headers = {"x-api-key": VALID_AUTH_KEYS[0]} if VALID_AUTH_KEYS else {}
            resp = await self._ensure_http().post(
                f"{VECTOR_SERVER_URL}/search",
                json={"query": query[:500], "top_k": 2},
                headers=headers,
                timeout=3.5,
            )
            if resp.status_code == 200:
                matches = [
                    str((m.get("metadata") or {}).get("content") or (m.get("metadata") or {}).get("text_content") or "").strip()
                    for m in resp.json().get("matches", [])
                    if float(m.get("score") or 0.0) > 0.45
                ]
                matches = [m for m in matches if m]
                if matches:
                    return "\nRelevant Deep Memory:\n" + "\n".join(f"- {m[:300]}" for m in matches)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        return ""

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "version": "Mark 54.1 Universal Live Omni-Engine",
            "supported_operators_count": len(self.PROVIDER_SPECS),
            "last_global_sync_epoch": self.last_global_sync,
            "vad_rms_threshold": VAD_RMS_THRESHOLD,
            "active_providers": {
                spec["id"]: {
                    "usable_keys": len(self.get_usable_keys(spec["id"])),
                    "sync_status": self.last_sync_status.get(spec["id"], {"status": "PENDING"}),
                    "text_models": self.get_healthy_models(f"{spec['id']}_TEXT")[:4],
                    "vision_models": self.get_healthy_models(f"{spec['id']}_VISION")[:3],
                    "stt_models": self.get_healthy_models(f"{spec['id']}_STT")[:2],
                }
                for spec in self.PROVIDER_SPECS
                if self.get_usable_keys(spec["id"])
            },
        }


omni_engine = LiveOmniOrchestrator()


# ==============================================================================
# 🔌 CONNECTION MANAGER (100% Preserved Interface + Client Registry + Broadcast)
# ==============================================================================
class ConnectionManager:
    """
    WebSocket connections ko manage karne ka master class.
    Yeh active phones (clients) aur unke session metadata ka track rakhega.
    """
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.client_info: Dict[int, Dict[str, Any]] = {}
        self.total_audio_turns: int = 0
        self.total_text_turns: int = 0

    async def connect(self, websocket: WebSocket, already_accepted: bool = False):
        if not already_accepted:
            await websocket.accept()
        if websocket not in self.active_connections:
            self.active_connections.append(websocket)
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.client_info[id(websocket)] = {
            "client": "PendingHandshake",
            "connected_at_utc": now_iso,
            "last_seen_utc": now_iso,
        }
        logger.info(f"🟢 New Client Connected. Total active: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        self.client_info.pop(id(websocket), None)
        logger.info(f"🔴 Client Disconnected. Total active: {len(self.active_connections)}")

    def update_client_meta(self, websocket: WebSocket, updates: Dict[str, Any]):
        info = self.client_info.setdefault(id(websocket), {})
        info.update(updates)
        info["last_seen_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    async def send_json(self, message: dict, websocket: WebSocket) -> bool:
        try:
            await websocket.send_json(message)
            return True
        except Exception as e:
            logger.error(f"Failed to send message: {_redact_secrets(str(e))}")
            return False

    async def broadcast_json(self, message: dict) -> int:
        delivered = 0
        for ws in list(self.active_connections):
            if await self.send_json(message, ws):
                delivered += 1
        return delivered

    def get_clients_summary(self) -> Dict[str, Any]:
        return {
            "active_clients": len(self.active_connections),
            "total_audio_turns": self.total_audio_turns,
            "total_text_turns": self.total_text_turns,
            "sessions": list(self.client_info.values()),
        }


manager = ConnectionManager()


# ==============================================================================
# 🎵 AUDIO PEAK + RMS VAD & WAV PACKAGING UTILITIES (Zero Extra Dependencies)
# ==============================================================================
def get_max_amplitude(pcm_bytes: bytes) -> int:
    count = len(pcm_bytes) // 2
    if count == 0:
        return 0
    samples = struct.unpack(f"<{count}h", pcm_bytes[: count * 2])
    return max(abs(s) for s in samples)


def get_rms_amplitude(pcm_bytes: bytes) -> float:
    """Computes 16-bit mono PCM Root-Mean-Square energy (strips 44-byte RIFF WAV header if present)."""
    payload = pcm_bytes[44:] if pcm_bytes.startswith(b"RIFF") and len(pcm_bytes) > 44 else pcm_bytes
    count = len(payload) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", payload[: count * 2])
    sum_sq = sum(s * s for s in samples)
    return math.sqrt(sum_sq / count)


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = VAD_SAMPLE_RATE) -> bytes:
    if pcm_bytes.startswith(b"RIFF"):
        return pcm_bytes
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return wav_io.getvalue()


def _build_system_prompt(vision_ctx: Dict[str, Any], has_images: bool, has_focused: bool, memory_block: str) -> str:
    speaker = str(vision_ctx.get("speaker") or "Boss").strip()
    camera_lens = str(vision_ctx.get("camera_lens") or "BACK")
    target_label = str(vision_ctx.get("target_label") or "")
    edith_hud = bool(vision_ctx.get("edith_hud_ready", False))
    low_light = bool(vision_ctx.get("is_low_light", False))

    if has_images:
        view_note = (
            f"DUAL-VIEW ACTIVE: Image 1 is wide {camera_lens} camera view; Image 2 is focused close-up of '{target_label}'. Prioritize Image 2 for fine text/details."
            if has_focused
            else f"Live camera frame from {camera_lens} camera (Lighting: {'Low Light' if low_light else 'Clear'})."
        )
        hud_rule = " Start reply with [TARGET: 2-4 word object name] so the AR HUD updates live." if edith_hud else ""
        return (
            f"You are Saarthi (Jarvis / E.D.I.T.H.), an ultra-intelligent multimodal AGI built by Amit Patel (AR PATEL STUDIO, India). "
            f"Address user naturally as '{speaker}'. {view_note}\n"
            f"Answer directly in crisp, spoken Hinglish (2-3 short sentences, zero Markdown symbols, no <think> tags).{hud_rule}{memory_block}"
        )

    return (
        f"You are Saarthi (Jarvis), an ultra-intelligent live voice AGI developed by Amit Patel (AR PATEL STUDIO, India). "
        f"Address user naturally as '{speaker}'. Reply directly in concise, natural spoken Hinglish (1-3 sentences, zero Markdown, zero emojis, no <think> tags) "
        f"so Android Text-to-Speech sounds smooth and human-like.{memory_block}"
    )


async def run_live_ai_turn(
    user_text: str,
    images: List[str],
    has_focused: bool,
    vision_ctx: Dict[str, Any],
    session_history: List[dict],
) -> Tuple[dict, List[dict]]:
    t0 = time.perf_counter()
    mem_block = await omni_engine.lookup_vector_memory(user_text)
    sys_prompt = _build_system_prompt(vision_ctx, bool(images), has_focused, mem_block)

    raw_reply, provider, model_id = await omni_engine.generate_response(
        user_prompt=user_text,
        system_prompt=sys_prompt,
        history=session_history,
        image_data_urls=images or None,
        max_tokens=450,
        temperature=0.65,
    )

    clean_reply = _sanitize_spoken_reply(raw_reply or "")
    if not clean_reply:
        clean_reply = "Boss, abhi sabhi AI servers busy hain. Ek second baad dubara boliye."

    updated_history = (session_history + [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": clean_reply},
    ])[-12:]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    response_payload = {
        "type": "ai_response",
        "reply": clean_reply,
        "user_text": user_text,
        "action": "NONE",
        "provider": provider,
        "model": model_id,
        "latency_ms": elapsed_ms,
    }
    return response_payload, updated_history


# ==============================================================================
# 🔄 LIFESPAN, MIDDLEWARE & AUTH
# ==============================================================================
async def _cleanup_rate_limiter_loop():
    while True:
        await asyncio.sleep(300)
        try:
            now = time.time()
            dead_ips = [ip for ip, dq in list(_request_log.items()) if not dq or now - dq[-1] > RATE_LIMIT_WINDOW * 2]
            for ip in dead_ips:
                _request_log.pop(ip, None)
        except Exception:
            pass


async def _background_model_sync_loop():
    try:
        await omni_engine.sync_all_live(force=True)
    except Exception as exc:
        logger.warning(f"Initial live model sync warning: {_redact_secrets(str(exc))}")
    while True:
        await asyncio.sleep(omni_engine.AUTO_SYNC_TTL_SEC)
        try:
            await omni_engine.sync_all_live(force=True)
        except Exception as exc:
            logger.warning(f"Scheduled live model sync warning: {_redact_secrets(str(exc))}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    active_list = [s["id"] for s in omni_engine.PROVIDER_SPECS if omni_engine.get_usable_keys(s["id"])]
    logger.info(
        f"🚀 Saarthi Live Omni-Engine (Render 5 • Mark 54.1 • AR PATEL STUDIO) booting up... "
        f"(AuthEnabled={AUTH_ENABLED}, VectorLinked={bool(VECTOR_SERVER_URL)}, RMSGate={VAD_RMS_THRESHOLD}, ActiveKeys={active_list})"
    )
    if not AUTH_ENABLED:
        logger.warning("⚠️ No SAARTHI_API_KEY / ROUTER_API_KEY configured — running in open dev mode!")
    rate_task = asyncio.create_task(_cleanup_rate_limiter_loop())
    sync_task = asyncio.create_task(_background_model_sync_loop())
    try:
        yield
    finally:
        rate_task.cancel()
        sync_task.cancel()
        await omni_engine.close()


# FastAPI App Initialization
app = FastAPI(
    title="Saarthi Live Omni-Engine",
    description="Real-Time WebSocket Audio Streaming, Whisper STT & Universal 16-Provider Multimodal AGI Server — AR PATEL STUDIO",
    version="54.1.0",
    lifespan=lifespan,
)

# Spec-Compliant CORS Middleware
ALLOWED_ORIGINS_ENV = (os.getenv("ALLOWED_ORIGINS") or "*").strip()
if ALLOWED_ORIGINS_ENV == "*":
    cors_origins, cors_creds = ["*"], False
else:
    cors_origins = [o.strip() for o in ALLOWED_ORIGINS_ENV.split(",") if o.strip()]
    cors_creds = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_creds,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def rate_limiter(request: Request, call_next):
    if request.url.path in RATE_LIMIT_EXEMPT_PATHS:
        return await call_next(request)
    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else "unknown")
    now = time.time()
    dq = _request_log[client_ip]
    while dq and now - dq[0] > RATE_LIMIT_WINDOW:
        dq.popleft()
    if len(dq) >= RATE_LIMIT_MAX_REQUESTS:
        return JSONResponse(status_code=429, content={"error": "Rate limit exceeded."})
    dq.append(now)
    return await call_next(request)


async def verify_api_key(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    candidate = (x_api_key or "").strip()
    if not candidate and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()
    if not _verify_token_constant_time(candidate):
        raise HTTPException(status_code=401, detail="Unauthorized Access")
    return True


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"💀 Unhandled Omni-WS Exception: {_redact_secrets(str(exc))}")
    return JSONResponse(status_code=500, content={"error": "Live Omni-Engine internal error boss."})


# ==============================================================================
# 📦 REST MODELS & ENDPOINTS (100% Preserved Root + Render Probes + Broadcast)
# ==============================================================================
class BroadcastPayload(BaseModel):
    type: str = Field(default="ai_response")
    reply: str = Field(..., min_length=1)
    action: str = Field(default="NONE")
    data: Dict[str, Any] = Field(default_factory=dict)


@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {
        "status": "Supreme Mainframe is Online.",
        "service": "WebSocket Audio Streaming API",
        "version": "54.1.0",
        "active_clients": len(manager.active_connections),
        "uptime_sec": int(time.time() - START_TIME),
    }


@app.api_route("/health", methods=["GET", "HEAD"])
async def health_check():
    return {
        "status": "ok",
        "service": "Saarthi Live Omni-Engine",
        "version": "54.1.0",
        "uptime_sec": int(time.time() - START_TIME),
        "active_clients": len(manager.active_connections),
        "auth_enabled": AUTH_ENABLED,
        "vector_linked": bool(VECTOR_SERVER_URL),
        "llm_catalog": omni_engine.get_telemetry(),
    }


@app.get("/api/clients", dependencies=[Depends(verify_api_key)])
async def get_active_clients():
    return manager.get_clients_summary()


@app.post("/api/broadcast", dependencies=[Depends(verify_api_key)])
async def broadcast_live_alert(req: BroadcastPayload):
    """Pushes real-time voice/alert payloads from Render 1 or n8n to all connected LiveAudioEngine phones."""
    envelope = {
        "type": req.type,
        "reply": req.reply,
        "action": req.action,
        "data": req.data,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    count = await manager.broadcast_json(envelope)
    return {"success": True, "delivered_clients": count}


@app.get("/api/llm/models", dependencies=[Depends(verify_api_key)])
async def get_llm_models():
    return omni_engine.get_telemetry()


@app.post("/api/llm/sync", dependencies=[Depends(verify_api_key)])
async def force_sync_llm_models():
    synced = await omni_engine.sync_all_live(force=True)
    return {"success": True, "synced": synced, "catalog": omni_engine.get_telemetry()}


# ==============================================================================
# ⚡ REAL-TIME WEBSOCKET LIVE AUDIO & VISION ENDPOINT (Non-Blocking Cancellable)
# ==============================================================================
@app.websocket("/ws/live_chat")
async def live_chat_endpoint(websocket: WebSocket):
    """
    Yeh wahi endpoint hai jahan Android ka LiveAudioEngine judega.
    URL: wss://<aapka-render-5-url>.onrender.com/ws/live_chat
    Supports auth via `?token=...`, `x-api-key`, `Authorization: Bearer`, OR `init` frame `token`.
    """
    query_token = (websocket.query_params.get("token") or "").strip()
    header_key = (websocket.headers.get("x-api-key") or "").strip()
    auth_hdr = (websocket.headers.get("authorization") or "").strip()
    if not header_key and auth_hdr.lower().startswith("bearer "):
        header_key = auth_hdr[7:].strip()

    provided_token = query_token or header_key
    authenticated = not AUTH_ENABLED

    if AUTH_ENABLED and provided_token:
        if _verify_token_constant_time(provided_token):
            authenticated = True
        else:
            await websocket.close(code=1008, reason="Unauthorized token")
            return

    await manager.connect(websocket)

    audio_buffer = bytearray()
    is_speaking = False
    speech_chunk_count = 0
    last_voice_time = time.time()
    latest_image_b64: Optional[str] = None
    latest_focused_b64: Optional[str] = None
    session_history: List[dict] = []
    abort_state = {"epoch": 0}
    active_turn_task: Optional[asyncio.Task] = None
    vision_ctx: Dict[str, Any] = {
        "speaker": "Boss",
        "camera_lens": "BACK",
        "edith_hud_ready": False,
        "is_low_light": False,
        "target_label": "",
    }

    def _cancel_active_turn(reason: str):
        nonlocal active_turn_task
        abort_state["epoch"] += 1
        if active_turn_task is not None and not active_turn_task.done():
            active_turn_task.cancel()
            logger.info(f"⚡ Cancelled in-flight AI turn task ({reason}).")
        active_turn_task = None

    async def _flush_audio_turn(raw_audio: bytes, img_main: Optional[str], img_focus: Optional[str], my_epoch: int):
        nonlocal session_history
        try:
            # Final Pre-STT RMS Silence Gate (blocks idle room/fan noise before calling Groq Whisper)
            overall_rms = get_rms_amplitude(raw_audio)
            if overall_rms < (VAD_RMS_THRESHOLD * 0.80):
                logger.debug(f"🔇 [PRE-STT RMS GATE] Dropped quiet buffer (rms={overall_rms:.1f})")
                return

            wav_bytes = pcm_to_wav_bytes(raw_audio, VAD_SAMPLE_RATE)
            user_text, stt_engine = await omni_engine.transcribe_wav(wav_bytes)
            if not user_text or abort_state["epoch"] != my_epoch:
                return

            logger.info(f"🗣️ Transcribed ({stt_engine} | rms={overall_rms:.0f}): {user_text}")
            await manager.send_json({"type": "transcription_update", "text": user_text}, websocket)

            # Give Android 180ms RTT window to intercept local 0ms commands & send abort_generation
            await asyncio.sleep(LOCAL_ABORT_GRACE_SEC)
            if abort_state["epoch"] != my_epoch:
                logger.info("⚡ Suppressed AI turn after abort_generation.")
                return

            imgs = [x for x in (img_main, img_focus) if x]
            resp_payload, updated_hist = await run_live_ai_turn(
                user_text=user_text,
                images=imgs,
                has_focused=bool(img_focus),
                vision_ctx=dict(vision_ctx),
                session_history=session_history,
            )
            if abort_state["epoch"] != my_epoch:
                logger.info("⚡ Discarded late AI response after abort_generation.")
                return

            session_history = updated_hist
            manager.total_audio_turns += 1
            await manager.send_json(resp_payload, websocket)
        except asyncio.CancelledError:
            logger.info("⚡ Audio AI turn task cancelled cleanly.")
        except Exception as exc:
            logger.error(f"💀 Audio turn task error: {_redact_secrets(str(exc))}")

    def _spawn_audio_turn(raw_audio: bytes, img_main: Optional[str], img_focus: Optional[str]):
        nonlocal active_turn_task
        if active_turn_task is not None and not active_turn_task.done():
            logger.debug("⏳ Previous audio turn still active — skipping overlapping silence flush.")
            return
        my_epoch = abort_state["epoch"]
        active_turn_task = asyncio.create_task(_flush_audio_turn(raw_audio, img_main, img_focus, my_epoch))

    try:
        while True:
            raw_data = await websocket.receive_text()
            try:
                payload = json.loads(raw_data)
                if not isinstance(payload, dict):
                    raise ValueError("Payload must be a JSON object")
            except Exception:
                await manager.send_json({"type": "error", "reply": "Invalid JSON frame", "action": "NONE"}, websocket)
                continue

            msg_type = str(payload.get("type") or "").strip().lower()

            # --------------------------------------------------------
            # 🫀 HEARTBEAT LISTENER: Render ka 100s timeout beat karne ke liye
            # --------------------------------------------------------
            if msg_type in ("heartbeat", "ping"):
                manager.update_client_meta(websocket, {})
                await manager.send_json({
                    "type": "heartbeat_ack",
                    "status": "alive",
                    "server_time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }, websocket)
                continue

            # --------------------------------------------------------
            # 🔐 INIT LISTENER: Jab Android pehli baar connect hota hai
            # --------------------------------------------------------
            if msg_type == "init":
                if AUTH_ENABLED and not authenticated:
                    init_token = str(payload.get("token") or payload.get("api_key") or "").strip()
                    if _verify_token_constant_time(init_token):
                        authenticated = True
                    else:
                        await websocket.close(code=1008, reason="Unauthorized init token")
                        return

                client_name = str(payload.get("client") or payload.get("device_id") or "Unknown").strip()
                if payload.get("speaker"):
                    vision_ctx["speaker"] = str(payload.get("speaker"))
                if payload.get("camera_lens"):
                    vision_ctx["camera_lens"] = str(payload.get("camera_lens"))
                if "edith_hud_ready" in payload:
                    vision_ctx["edith_hud_ready"] = bool(payload.get("edith_hud_ready"))

                manager.update_client_meta(websocket, {"client": client_name, "speaker": vision_ctx["speaker"]})
                logger.info(f"🛠️ Handshake successful with: {client_name}")
                await manager.send_json({
                    "type": "system",
                    "reply": "Connection established with Supreme Mainframe.",
                    "action": "NONE",
                }, websocket)
                continue

            if not authenticated:
                await manager.send_json({"type": "error", "reply": "Authentication required via init token.", "action": "NONE"}, websocket)
                continue

            # --------------------------------------------------------
            # ⚡ ABORT GENERATION LISTENER (Local Android Command / Hallucination Takeover)
            # --------------------------------------------------------
            if msg_type == "abort_generation":
                reason = str(payload.get("reason") or "client_abort")
                _cancel_active_turn(reason)
                audio_buffer.clear()
                is_speaking = False
                speech_chunk_count = 0
                continue

            # --------------------------------------------------------
            # 🎤 AUDIO STREAM LISTENER: Dual Peak+RMS VAD + Non-Blocking STT/AGI
            # --------------------------------------------------------
            if msg_type == "audio_stream":
                b64_audio = payload.get("data")
                b64_img = payload.get("image_data")
                b64_focus = payload.get("focused_image_data")
                is_final_chunk = bool(payload.get("is_final", False))

                if b64_img and len(str(b64_img)) <= MAX_IMAGE_B64_CHARS:
                    latest_image_b64 = str(b64_img)
                if b64_focus and len(str(b64_focus)) <= MAX_IMAGE_B64_CHARS:
                    latest_focused_b64 = str(b64_focus)
                if payload.get("camera_lens"):
                    vision_ctx["camera_lens"] = str(payload.get("camera_lens"))
                if "is_low_light" in payload:
                    vision_ctx["is_low_light"] = bool(payload.get("is_low_light"))
                if payload.get("target_label"):
                    vision_ctx["target_label"] = str(payload.get("target_label"))

                if not b64_audio:
                    continue

                try:
                    chunk_bytes = base64.b64decode(b64_audio)
                except Exception:
                    continue

                # Case A: Client sent a complete WAV file directly (RIFF header)
                if chunk_bytes.startswith(b"RIFF"):
                    img_m, img_f = latest_image_b64, latest_focused_b64
                    latest_image_b64, latest_focused_b64 = None, None
                    _spawn_audio_turn(chunk_bytes, img_m, img_f)
                    continue

                # Case B: Continuous 16kHz 16-bit mono PCM streaming with Dual Peak + RMS VAD
                amp = get_max_amplitude(chunk_bytes)
                rms = get_rms_amplitude(chunk_bytes)
                audio_buffer.extend(chunk_bytes)

                if amp > VAD_AMPLITUDE_THRESHOLD and rms >= VAD_RMS_THRESHOLD:
                    speech_chunk_count += 1
                    last_voice_time = time.time()
                    if speech_chunk_count >= VAD_MIN_SPEECH_CHUNKS:
                        is_speaking = True

                # Discard idle background noise before real speech begins (keep short 0.5s pre-roll)
                if not is_speaking and len(audio_buffer) > VAD_SAMPLE_RATE * 2:
                    del audio_buffer[:-VAD_SAMPLE_RATE]
                    speech_chunk_count = 0

                silence_elapsed = (time.time() - last_voice_time) > VAD_SILENCE_SEC
                should_flush = (
                    (is_final_chunk and len(audio_buffer) > 4000)
                    or (is_speaking and silence_elapsed and len(audio_buffer) >= VAD_MIN_AUDIO_BYTES)
                    or (is_speaking and len(audio_buffer) >= VAD_MAX_AUDIO_BYTES)
                )
                if should_flush:
                    is_speaking = False
                    speech_chunk_count = 0
                    pcm_copy = bytes(audio_buffer)
                    audio_buffer.clear()
                    img_m, img_f = latest_image_b64, latest_focused_b64
                    latest_image_b64, latest_focused_b64 = None, None
                    _spawn_audio_turn(pcm_copy, img_m, img_f)

            # --------------------------------------------------------
            # 💬 TEXT COMMAND LISTENER: Real Multi-Provider AGI & Vision
            # --------------------------------------------------------
            elif msg_type == "text_command":
                user_text = str(payload.get("data") or payload.get("message") or "").strip()
                b64_img = payload.get("image_data")
                b64_focus = payload.get("focused_image_data")
                if payload.get("camera_lens"):
                    vision_ctx["camera_lens"] = str(payload.get("camera_lens"))
                if "is_low_light" in payload:
                    vision_ctx["is_low_light"] = bool(payload.get("is_low_light"))
                if payload.get("target_label"):
                    vision_ctx["target_label"] = str(payload.get("target_label"))

                if not user_text:
                    await manager.send_json({"type": "ai_response", "reply": "Boss, command khali aaya hai.", "action": "NONE"}, websocket)
                    continue

                _cancel_active_turn("superseded_by_text_command")
                logger.info(f"💬 Text command received: {user_text[:120]}")
                imgs = [str(x) for x in (b64_img, b64_focus) if x and len(str(x)) <= MAX_IMAGE_B64_CHARS]
                resp_payload, session_history = await run_live_ai_turn(
                    user_text=user_text,
                    images=imgs,
                    has_focused=bool(b64_focus),
                    vision_ctx=dict(vision_ctx),
                    session_history=session_history,
                )
                manager.total_text_turns += 1
                await manager.send_json(resp_payload, websocket)

            else:
                logger.warning(f"⚠️ Unknown message type: {msg_type}")
                await manager.send_json({
                    "type": "error",
                    "reply": f"Unknown message type: {msg_type}",
                    "action": "NONE",
                }, websocket)

    except WebSocketDisconnect:
        logger.warning("⚠️ WebSocket disconnected cleanly by the client.")
    except Exception as e:
        logger.error(f"💀 WebSocket Exception: {_redact_secrets(str(e))}")
    finally:
        _cancel_active_turn("websocket_closed")
        manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
