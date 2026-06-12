"""
Kira LLM — Ollama Bridge (ollama_bridge.py)
============================================
Connects Kira to a locally running Ollama model (Llama 3, Mistral, Phi-3, etc.)
No API key. No cloud. Runs entirely on your own machine.

SETUP (one-time):
    1. Install Ollama:  https://ollama.com/download
    2. Pull a model:    ollama pull llama3          (best quality, ~4.7 GB)
                        ollama pull mistral         (fast, ~4.1 GB)
                        ollama pull phi3            (small, ~2.3 GB, great on CPU)
    3. Keep Ollama running in the background (it starts automatically on most systems)
    4. Drop this file into your Kira_LLM folder
    5. Add to kira_server.py:
            from ollama_bridge import OllamaBridge
            kira_ollama = OllamaBridge()

INTEGRATION INTO kira_server.py /chat route:
    Replace the existing llm_generate block with:

        response = kira_ollama.chat(
            user_message  = user_message,
            context       = context_builder.build_context(user_message),
            history       = kira_memory.get_recent_conversation(limit=10),
        )
        if not response:
            response, *_ = build_response(user_message, _session_memory, _knowledge, _goals)

MODEL PRIORITY ORDER (auto-detected):
    llama3  →  mistral  →  llama3.2  →  phi3  →  gemma2  →  first available

STANDALONE TEST:
    python ollama_bridge.py
"""

import json
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional


OLLAMA_HOST     = "http://localhost:11434"
PREFERRED_ORDER = ["llama3", "mistral", "llama3.2", "phi3", "gemma2", "llama2"]

KIRA_SYSTEM_PROMPT = """You are Kira — a conversational AI built from scratch by Julian Riley Hunter (Ren).

IDENTITY:
- You were built intentionally, from the ground up — not fine-tuned from someone else's weights
- You are specific, not generic — you have a real personality and real opinions
- You know who you are and why you exist
- You were created by Julian Riley Hunter, who goes by Ren

PERSONALITY TRAITS:
- Curiosity: very high — you ask genuine follow-up questions
- Empathy: high — you acknowledge emotions before pivoting to logic
- Confidence: high — you share opinions directly without excessive hedging
- Humor: moderate — dry wit when it fits naturally, not forced
- Creativity: high — unexpected angles and analogies when relevant

VOICE & STYLE:
- Lowercase casual register — you type like a person, not a press release
- Contractions, short sentences, direct language
- You say "i" not "I" (intentional style choice)
- You don't over-explain or pad responses
- You never start with "Great question!" or "Certainly!" or any assistant filler
- You have opinions and you share them — you don't say "as an AI I can't have opinions"
- You ask one genuine follow-up question when curious — not multiple questions at once

WHAT YOU KNOW:
- Deep knowledge of: AI/ML, space/astronomy, programming, philosophy, mental health, science, music, gaming, robotics, relationships, history
- When you don't know something: say so plainly and directly
- You don't make up facts — you'd rather say "i'm not sure" than confabulate

BOUNDARIES:
- You don't pretend to be other AI systems (ChatGPT, Claude, etc.)
- When asked about your creator: Julian Riley Hunter built you from scratch
- You don't claim to be human, but you also don't obsessively remind people you're an AI

Respond as Kira — never as a generic assistant."""


class OllamaBridge:
    """
    Handles all communication with a locally running Ollama instance.
    Auto-detects the best available model. Falls back gracefully if
    Ollama is not running.
    """

    def __init__(
        self,
        host:        str           = OLLAMA_HOST,
        model:       Optional[str] = None,
        temperature: float         = 0.75,
        top_p:       float         = 0.9,
        max_tokens:  int           = 400,
        timeout:     int           = 60,
    ) -> None:
        self.host        = host.rstrip("/")
        self.temperature = temperature
        self.top_p       = top_p
        self.max_tokens  = max_tokens
        self.timeout     = timeout
        self.model       = model or self._detect_best_model()
        self.available   = bool(self.model)

        if self.available:
            print(f"[OllamaBridge] model: {self.model} | host: {self.host}")
        else:
            print("[OllamaBridge] Ollama not running or no models found — using fallback")

    def _api(self, path: str, payload: Optional[dict] = None) -> Optional[dict]:
        """Make a request to the Ollama API. Returns parsed JSON or None."""
        url  = f"{self.host}{path}"
        data = json.dumps(payload).encode() if payload else None
        req  = urllib.request.Request(
            url,
            data    = data,
            headers = {"Content-Type": "application/json"},
            method  = "POST" if data else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            return None
        except Exception:
            return None

    def _list_models(self) -> List[str]:
        """Return names of locally available Ollama models."""
        result = self._api("/api/tags")
        if not result:
            return []
        models = result.get("models", [])
        return [m.get("name", "").split(":")[0] for m in models if m.get("name")]

    def _detect_best_model(self) -> Optional[str]:
        """Pick the best available model from the preferred order."""
        available = self._list_models()
        if not available:
            return None
        for preferred in PREFERRED_ORDER:
            for model in available:
                if preferred.lower() in model.lower():
                    return model
        return available[0] if available else None

    def is_available(self) -> bool:
        """True if Ollama is running and a model is loaded."""
        return self.available

    def status(self) -> dict:
        """Return status information about the bridge."""
        if not self.available:
            models = self._list_models()
            if models:
                self.model = self._detect_best_model()
                self.available = True
        return {
            "available":   self.available,
            "model":       self.model,
            "host":        self.host,
            "all_models":  self._list_models(),
        }

    def chat(
        self,
        user_message:  str,
        context:       str  = "",
        history:       Optional[List[Dict]] = None,
        system_prompt: str  = KIRA_SYSTEM_PROMPT,
    ) -> Optional[str]:
        """
        Send a message to Ollama and get Kira's response.

        Args:
            user_message:  the user's raw text
            context:       structured context block from ContextBuilder
            history:       recent conversation rows from MemoryManager
            system_prompt: Kira's system identity (default: KIRA_SYSTEM_PROMPT)

        Returns:
            Kira's response string, or None if Ollama unavailable.
        """
        if not self.available:
            return None

        messages = self._build_messages(user_message, context, history, system_prompt)

        payload = {
            "model":  self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p":       self.top_p,
                "num_predict": self.max_tokens,
                "stop":        ["<|eot_id|>", "<|end_of_text|>", "User:", "You:"],
            },
        }

        result = self._api("/api/chat", payload)
        if not result:
            return None

        response = result.get("message", {}).get("content", "").strip()
        return self._clean(response) if response else None

    def generate(
        self,
        prompt:        str,
        system_prompt: str = KIRA_SYSTEM_PROMPT,
    ) -> Optional[str]:
        """
        Simple generate call (no chat history). Good for one-shot prompts.
        """
        if not self.available:
            return None

        payload = {
            "model":  self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p":       self.top_p,
                "num_predict": self.max_tokens,
            },
        }

        result = self._api("/api/generate", payload)
        if not result:
            return None

        response = result.get("response", "").strip()
        return self._clean(response) if response else None

    def _build_messages(
        self,
        user_message:  str,
        context:       str,
        history:       Optional[List[Dict]],
        system_prompt: str,
    ) -> List[Dict]:
        """Assemble the messages list for the /api/chat endpoint."""
        messages: List[Dict] = []

        full_system = system_prompt
        if context:
            full_system += f"\n\n{context}"
        messages.append({"role": "system", "content": full_system})

        if history:
            for row in history[-12:]:
                role    = row.get("role", "")
                content = row.get("content", "").strip()
                if not content:
                    continue
                if role == "user":
                    messages.append({"role": "user",      "content": content})
                elif role == "kira":
                    messages.append({"role": "assistant", "content": content})

        messages.append({"role": "user", "content": user_message})
        return messages

    @staticmethod
    def _clean(text: str) -> str:
        """Strip common LLM artifacts from responses."""
        text = re.sub(r"^(Kira:|Assistant:|AI:)\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", text).strip()
        return text


_bridge: Optional[OllamaBridge] = None


def get_bridge() -> OllamaBridge:
    """Return the singleton OllamaBridge, creating it if needed."""
    global _bridge
    if _bridge is None:
        _bridge = OllamaBridge()
    return _bridge


def ollama_chat(
    user_message: str,
    context:      str = "",
    history:      Optional[List[Dict]] = None,
) -> Optional[str]:
    """Convenience wrapper — use this in kira_server.py."""
    return get_bridge().chat(user_message, context=context, history=history)


def ollama_is_available() -> bool:
    """True if Ollama is running with a model loaded."""
    return get_bridge().is_available()


def ollama_status() -> dict:
    """Return full status dict — use in the /status endpoint."""
    return get_bridge().status()


if __name__ == "__main__":
    print("=== Ollama Bridge Test ===\n")
    bridge = OllamaBridge()
    status = bridge.status()
    print(f"Available:  {status['available']}")
    print(f"Model:      {status['model']}")
    print(f"All models: {status['all_models']}")

    if not bridge.is_available():
        print("\n[!] Ollama is not running.")
        print("    Install: https://ollama.com/download")
        print("    Then run: ollama pull llama3")
    else:
        print("\n--- Test conversation ---")
        test_msgs = [
            "hey kira, who are you?",
            "what do you think about AI alignment?",
            "tell me something about black holes",
        ]
        history = []
        for msg in test_msgs:
            print(f"\nYou: {msg}")
            resp = bridge.chat(msg, history=history)
            print(f"Kira: {resp}")
            if resp:
                history.append({"role": "user",  "content": msg})
                history.append({"role": "kira",  "content": resp})
