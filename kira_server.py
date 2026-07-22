"""
Kira LLM — Server (kira_server.py)
====================================
Drop-in replacement for the original kira_server.py.

THREE-TIER RESPONSE PRIORITY
─────────────────────────────
1. Ollama  (local Llama3 / Mistral / Phi3 — ChatGPT-quality, no API key)
2. KiraLLM checkpoint  (your trained model from train.py)
3. Fragment assembly   (always works, no model required)

Fixes from original
───────────────────
• KV-cache warmup bug in model.py generate() — fixed in model.py directly
• context_builder was imported but never called — wired in properly here
• python-dotenv now loaded at startup so .env works
• /models and /models/switch routes for Ollama model swapping

Usage
─────
    python kira_server.py          # default port 5000
    PORT=8080 python kira_server.py
"""

import os
import sys

# Load .env file if present (needs python-dotenv installed)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import json
import threading
import time
from typing import Optional

import torch
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS

# ── Local imports ─────────────────────────────────────────────
from tokenizer           import KiraTokenizer
from model               import KiraLLM
from context_builder     import ContextBuilder
from memory_manager      import MemoryManager
from memory_extractor    import MemoryExtractor
from memory_consolidation import MemoryConsolidator
from personality_engine  import PersonalityEngine
from emotional_state     import EmotionEngine
from reflection_engine   import ReflectionEngine
from learning_engine     import LearningEngine

# Ollama bridge (new — provides local Llama/Mistral brain)
try:
    from ollama_bridge import OllamaBridge, KIRA_SYSTEM_PROMPT
    _OLLAMA_AVAILABLE = True
except ImportError:
    _OLLAMA_AVAILABLE = False

# ── Fragment fallback ──────────────────────────────────────────
try:
    from kira import KiraEngine
    _KIRA_ENGINE = KiraEngine()
except Exception:
    _KIRA_ENGINE = None

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

PORT         = int(os.environ.get("PORT", 5000))
CHECKPOINT   = os.environ.get("KIRA_CHECKPOINT", "checkpoints/best.pt")
DEVICE       = os.environ.get("KIRA_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CONV_TURNS   = int(os.environ.get("KIRA_CONV_TURNS", 20))
CONSOLIDATE_EVERY = int(os.environ.get("KIRA_CONSOLIDATE_EVERY", 20))

# ═══════════════════════════════════════════════════════════════
# FLASK APP
# ═══════════════════════════════════════════════════════════════

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

# ═══════════════════════════════════════════════════════════════
# COMPONENT INITIALISATION
# ═══════════════════════════════════════════════════════════════

kira_memory      = MemoryManager()
kira_personality = PersonalityEngine()
kira_emotions    = EmotionEngine()
kira_extractor   = MemoryExtractor(kira_memory)
kira_consolidator = MemoryConsolidator(kira_memory)
kira_reflector   = ReflectionEngine(kira_memory)
kira_learner     = LearningEngine(kira_memory)
context_builder = ContextBuilder(
    memory_manager=kira_memory,
    personality_engine=kira_personality,
    emotion_engine=kira_emotions,
    reflection_engine=kira_reflector,
    learning_engine=kira_learner,
)

# ── Ollama bridge ──────────────────────────────────────────────
ollama: Optional["OllamaBridge"] = None
if _OLLAMA_AVAILABLE:
    try:
        ollama = OllamaBridge()
    except Exception as e:
        print(f"[KIRA] Ollama init failed: {e}")
        ollama = None

# ── KiraLLM checkpoint ─────────────────────────────────────────
kira_model: Optional[KiraLLM]      = None
kira_tokenizer: Optional[KiraTokenizer] = None

if os.path.exists(CHECKPOINT):
    try:
        kira_model     = KiraLLM.from_checkpoint(CHECKPOINT, device=DEVICE)
        kira_model.eval()
        tok_path = os.path.join("data", "tokenizer.json")
        if os.path.exists(tok_path):
            kira_tokenizer = KiraTokenizer.load(tok_path)
        print(f"[KIRA] KiraLLM: loaded {CHECKPOINT} ({kira_model.num_parameters()/1e6:.1f}M params)")
    except Exception as e:
        print(f"[KIRA] KiraLLM load failed: {e}")
        kira_model = None

# ── Startup banner ─────────────────────────────────────────────
print()
print("=" * 52)
print("  Kira — startup")
print("=" * 52)
print(f"  Ollama:    {'ACTIVE — ' + ollama.model if ollama and ollama.is_available() else 'not running'}")
print(f"  KiraLLM:   {'loaded' if kira_model else 'no checkpoint (run train.py)'}")
print(f"  Fallback:  fragment assembly (always on)")
print(f"  Device:    {DEVICE}")
print(f"  Port:      {PORT}")
print("=" * 52)
print()

# ── Turn counter (for periodic consolidation) ──────────────────
_turn_count = 0
_turn_lock  = threading.Lock()


def _maybe_consolidate() -> None:
    global _turn_count
    with _turn_lock:
        _turn_count += 1
        if _turn_count % CONSOLIDATE_EVERY == 0:
            threading.Thread(
                target=kira_consolidator.consolidate,
                daemon=True,
            ).start()


# ═══════════════════════════════════════════════════════════════
# GENERATION HELPERS
# ═══════════════════════════════════════════════════════════════

def _generate_with_kira_llm(prompt: str, max_tokens: int = 200) -> Optional[str]:
    """Run KiraLLM checkpoint inference. Returns None on failure."""
    if kira_model is None or kira_tokenizer is None:
        return None
    try:
        ids   = kira_tokenizer.encode(prompt)
        idx   = torch.tensor([ids], dtype=torch.long, device=DEVICE)
        stop  = kira_tokenizer.encode("<eos>")
        stop_token = stop[0] if stop else None
        with torch.no_grad():
            out = kira_model.generate(
                idx,
                max_new_tokens=max_tokens,
                temperature=0.8,
                top_k=40,
                top_p=0.95,
                stop_token=stop_token,
            )
        new_ids = out[0, len(ids):].tolist()
        text    = kira_tokenizer.decode(new_ids)
        for marker in ["<eos>", "<usr>", "<kir>"]:
            text = text.split(marker)[0]
        return text.strip() or None
    except Exception as e:
        print(f"[kira_llm] generation error: {e}")
        return None


def _generate_fragment(message: str, history: list) -> str:
    """Always-available fragment fallback."""
    if _KIRA_ENGINE:
        try:
            return _KIRA_ENGINE.respond(message, history)
        except Exception:
            pass
    return "i'm thinking. what did you mean by that?"


# ═══════════════════════════════════════════════════════════════
# ROUTES — CHAT
# ═══════════════════════════════════════════════════════════════

@app.route("/chat", methods=["POST"])
def chat():
    data    = request.get_json(force=True, silent=True) or {}
    message = (data.get("message") or data.get("input") or "").strip()
    if not message:
        return jsonify({"error": "empty message"}), 400

    # Update emotional state from incoming message
    kira_emotions.update_from_message(message)

    # Retrieve recent conversation history
    history = kira_memory.get_recent_conversation(limit=CONV_TURNS * 2)

    # ── Tier 1: Ollama ────────────────────────────────────────
    if ollama and ollama.is_available():
        try:
            context = context_builder.build(message, history)
            response = ollama.chat(
                user_message=message,
                history=history,
                system_context=context,
            )
            if response:
                kira_memory.save_conversation_turn(message, response)
                kira_extractor.extract_and_save(message, response)
                _maybe_consolidate()
                return jsonify({"response": response, "mode": "ollama"})
        except Exception as e:
            print(f"[ollama] error: {e}")

    # ── Tier 2: KiraLLM checkpoint ────────────────────────────
    if kira_model and kira_tokenizer:
        try:
            context = context_builder.build(message, history)
            # Build prompt in Kira format
            prompt_parts = []
            if context:
                prompt_parts.append(context)
            for turn in history[-10:]:
                role = turn.get("role", "")
                text = turn.get("content", "")
                if role == "user":
                    prompt_parts.append(f"<usr>{text}<eos>")
                elif role == "kira":
                    prompt_parts.append(f"<kir>{text}<eos>")
            prompt_parts.append(f"<usr>{message}<eos><kir>")
            prompt = "\n".join(prompt_parts)

            response = _generate_with_kira_llm(prompt)
            if response:
                kira_memory.save_conversation_turn(message, response)
                kira_extractor.extract_and_save(message, response)
                _maybe_consolidate()
                return jsonify({"response": response, "mode": "kira_llm"})
        except Exception as e:
            print(f"[kira_llm] error: {e}")

    # ── Tier 3: Fragment assembly ──────────────────────────────
    response = _generate_fragment(message, history)
    kira_memory.save_conversation_turn(message, response)
    _maybe_consolidate()
    return jsonify({"response": response, "mode": "fragment"})


# ═══════════════════════════════════════════════════════════════
# ROUTES — STATUS
# ═══════════════════════════════════════════════════════════════

@app.route("/status")
def status():
    ollama_info = {}
    if ollama:
        ollama_info = {
            "available": ollama.is_available(),
            "model":     ollama.model,
            "base_url":  ollama.base_url,
        }
    kira_llm_info = {}
    if kira_model:
        kira_llm_info = {
            "available":  True,
            "checkpoint": CHECKPOINT,
            "parameters": kira_model.num_parameters(),
            "device":     DEVICE,
        }
    mem_stats = kira_memory.stats()
    return jsonify({
        "ollama":    ollama_info,
        "kira_llm":  kira_llm_info,
        "fragment":  {"available": True},
        "memory":    mem_stats,
        "emotions":  kira_emotions.emotions,
        "traits":    kira_personality.traits,
    })


# ═══════════════════════════════════════════════════════════════
# ROUTES — MODELS (Ollama)
# ═══════════════════════════════════════════════════════════════

@app.route("/models")
def list_models():
    if not ollama:
        return jsonify({"error": "Ollama not initialised"}), 503
    models = ollama.list_models()
    return jsonify({"models": models, "current": ollama.model})


@app.route("/models/switch", methods=["POST"])
def switch_model():
    if not ollama:
        return jsonify({"error": "Ollama not initialised"}), 503
    data  = request.get_json(force=True, silent=True) or {}
    model = (data.get("model") or "").strip()
    if not model:
        return jsonify({"error": "missing 'model' field"}), 400
    ok = ollama.switch_model(model)
    if ok:
        return jsonify({"ok": True, "model": ollama.model})
    return jsonify({"error": f"model '{model}' not available"}), 404


# ═══════════════════════════════════════════════════════════════
# ROUTES — MEMORY
# ═══════════════════════════════════════════════════════════════

@app.route("/memory/save", methods=["POST"])
def memory_save():
    data = request.get_json(force=True, silent=True) or {}
    try:
        memory_id = kira_memory.save_memory(
            memory_type=data.get("type", "user_fact"),
            content=data.get("content", ""),
            importance=int(data.get("importance", 3)),
        )
        return jsonify({"ok": True, "id": memory_id})
    except (ValueError, KeyError) as e:
        return jsonify({"error": str(e)}), 400


@app.route("/memory/search")
def memory_search():
    q    = request.args.get("q", "")
    mtype = request.args.get("type")
    results = kira_memory.search_memories(q, limit=20, memory_type=mtype)
    return jsonify({"results": results})


@app.route("/memory/delete/<int:memory_id>", methods=["DELETE"])
def memory_delete(memory_id: int):
    ok = kira_memory.delete_memory(memory_id)
    return jsonify({"ok": ok})


@app.route("/memory/consolidate", methods=["POST"])
def memory_consolidate():
    result = kira_consolidator.consolidate()
    return jsonify(result)


@app.route("/memory/stats")
def memory_stats():
    return jsonify(kira_memory.stats())


@app.route("/memory/clear", methods=["POST"])
def memory_clear():
    n = kira_memory.clear_conversation()
    return jsonify({"cleared_turns": n // 2})


# ═══════════════════════════════════════════════════════════════
# ROUTES — REFLECTION / LEARNING
# ═══════════════════════════════════════════════════════════════

@app.route("/reflect", methods=["POST"])
def reflect():
    try:
        result = kira_reflector.reflect()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/learn", methods=["POST"])
def learn():
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text", "")
    try:
        result = kira_learner.learn(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ═══════════════════════════════════════════════════════════════
# ROUTES — PERSONALITY & EMOTIONS
# ═══════════════════════════════════════════════════════════════

@app.route("/personality", methods=["GET"])
def get_personality():
    return jsonify({"traits": kira_personality.traits, "bonds": kira_personality.special_bonds})


@app.route("/personality/set", methods=["POST"])
def set_personality():
    data = request.get_json(force=True, silent=True) or {}
    trait = data.get("trait", "")
    value = data.get("value")
    if not trait or value is None:
        return jsonify({"error": "need 'trait' and 'value'"}), 400
    try:
        kira_personality.set_trait(trait, int(value))
        return jsonify({"ok": True, "traits": kira_personality.traits})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/emotions")
def get_emotions():
    return jsonify(kira_emotions.emotions)


# ═══════════════════════════════════════════════════════════════
# ROUTES — UI
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_file("kira_chat.html")


@app.route("/health")
def health():
    return jsonify({"ok": True})


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
