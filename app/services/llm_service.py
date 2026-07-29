"""
Sanjeevani Triage System - Dynamic LLM Service
================================================
Supports multiple LLM providers via .env configuration:
- Google (Gemma 4) via HuggingFace Inference API
- OpenAI (GPT-4, GPT-4o-mini)
- Anthropic (Claude)
- HuggingFace (any model via inference API)
- Ollama (local models)
- Custom (OpenAI-compatible endpoints)

Switch providers by changing the .env file:
    LLM_PROVIDER=ollama
    LLM_MODEL=llama3.1
"""

import json
import logging
import os
import httpx
from typing import Optional

from app.settings import Settings

logger = logging.getLogger("sanjeevani-llm")


class LLMService:
    """Dynamic LLM service supporting multiple providers."""

    PROVIDER_ENDPOINTS = {
        "google": {
            "base_url": "https://generativelanguage.googleapis.com/v1beta",
            "api_key_env": "GOOGLE_API_KEY",
            "description": "Google Gemini/Gemma models",
        },
        "openai": {
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
            "description": "OpenAI GPT models",
        },
        "anthropic": {
            "base_url": "https://api.anthropic.com",
            "api_key_env": "ANTHROPIC_API_KEY",
            "description": "Anthropic Claude models",
        },
        "huggingface": {
            "base_url": "https://api-inference.huggingface.co/models",
            "api_key_env": "HF_TOKEN",
            "description": "HuggingFace Inference API",
        },
        "custom": {
            "base_url": "",
            "api_key_env": "CUSTOM_API_KEY",
            "description": "Custom OpenAI-compatible endpoint",
        },
        "ollama": {
            "base_url": "http://localhost:11434/api",
            "api_key_env": None,
            "description": "Local Ollama models",
        },
    }

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        self.settings = Settings()
        self.provider = provider or self.settings.LLM_PROVIDER
        self.model = model or self.settings.LLM_MODEL
        self.client = httpx.Client(timeout=self.settings.LLM_REQUEST_TIMEOUT_SECONDS)
        # Pre-check Ollama availability
        self._ollama_available = None

    def _check_ollama_available(self) -> bool:
        """Check if Ollama is reachable."""
        if self._ollama_available is not None:
            return self._ollama_available
        try:
            resp = self.client.get("http://localhost:11434/api/tags", timeout=min(20, max(10, self.settings.LLM_REQUEST_TIMEOUT_SECONDS // 90)))
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                # Check if our target model exists
                for m in models:
                    if m.startswith(self.model) or self.model.startswith(m):
                        self._ollama_available = True
                        logger.info(f"Ollama model '{self.model}' available. Models: {models}")
                        return True
                logger.warning(f"Ollama running but model '{self.model}' not found. Available: {models}")
                # Try a fallback model
                if models:
                    self.model = models[0]
                    logger.info(f"Falling back to Ollama model: {self.model}")
                    self._ollama_available = True
                    return True
                self._ollama_available = False
                return False
            else:
                logger.warning(f"Ollama returned status {resp.status_code}")
                self._ollama_available = False
                return False
        except Exception as e:
            logger.error(f"Ollama not reachable: {str(e)}")
            self._ollama_available = False
            return False

    def get_api_key(self) -> str:
        """Get the API key for the current provider."""
        provider_info = self.PROVIDER_ENDPOINTS.get(self.provider, {})
        key_env = provider_info.get("api_key_env", "")
        return os.getenv(key_env, "")

    def transcribe_audio(self, audio_path: str, language: Optional[str] = None) -> str:
        """
        Transcribe audio using Gemma 4 multimodal capabilities.
        Note: This uses the 'google' provider logic for multimodal input.
        """
        if self.provider not in ("google", "huggingface"):
            return "[Error] Gemma 4 audio transcription requires Google or HuggingFace provider."

        # For Google API (Gemini/Gemma 4)
        if self.provider == "google":
            return self._transcribe_google(audio_path, language)
        else:
            return self._transcribe_huggingface(audio_path, language)

    def analyze_multimodal(self, prompt: str, image_path: Optional[str] = None, audio_path: Optional[str] = None, mime_type: str = "image/png") -> str:
        """Analyze multimodal input (image or audio) with a prompt using Gemma 4."""
        if self.provider != "google":
            return "[Error] Native multimodal analysis requires Google provider."

        api_key = os.getenv("GOOGLE_API_KEY", self.settings.HF_TOKEN)
        model_name = self.model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"

        import base64
        parts = [{"text": prompt}]
        
        if image_path:
            with open(image_path, "rb") as f:
                img_data = base64.b64encode(f.read()).decode("utf-8")
            parts.append({"inline_data": {"mime_type": mime_type, "data": img_data}})
        
        if audio_path:
            with open(audio_path, "rb") as f:
                audio_data = base64.b64encode(f.read()).decode("utf-8")
            
            # Determine correct MIME type
            ext = Path(audio_path).suffix.lower()
            audio_mime = "audio/wav"
            if ext == ".mp3": audio_mime = "audio/mpeg"
            elif ext == ".webm": audio_mime = "audio/webm"
            elif ext == ".m4a": audio_mime = "audio/mp4"
            
            parts.append({"inline_data": {"mime_type": audio_mime, "data": audio_data}})

        data = {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.2}
        }

        try:
            response = self.client.post(url, json=data, timeout=120)
            if response.status_code == 200:
                result = response.json()
                return result["candidates"][0]["content"]["parts"][0]["text"].strip()
            else:
                return f"[LLM Error] Multimodal API returned {response.status_code}: {response.text[:200]}"
        except Exception as e:
            return f"[LLM Error] Multimodal analysis failed: {str(e)}"

    def _transcribe_google(self, audio_path: str, language: Optional[str]) -> str:
        """Call Google Gemini/Gemma API for audio transcription."""
        prompt = "Transcribe the following audio accurately. "
        if language and language != "unknown":
            prompt += f"The audio is in {language}. "
        prompt += "Return only the transcription."
        return self.analyze_multimodal(prompt, audio_path=audio_path)

    def _transcribe_huggingface(self, audio_path: str, language: Optional[str]) -> str:
        """Call HuggingFace Inference API for audio transcription."""
        # Placeholder for HF implementation if needed, for now return error or fallback
        return "[Error] HuggingFace audio transcription not yet implemented in this service."

    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None,
                 language: Optional[str] = None,
                 tools: Optional[list] = None,
                 **kwargs) -> str:
        """
        Generate a response from the LLM.

        Args:
            prompt: User prompt
            system_prompt: Optional system instruction
            temperature: Override temperature
            max_tokens: Override max tokens
            language: Target language code (e.g., 'hi', 'te') for response
        """
        provider = self.provider.lower()

        if provider in ("google", "gemini"):
            return self._call_google(prompt, system_prompt, temperature, max_tokens, tools=tools)
        elif provider in ("openai",):
            return self._call_openai(prompt, system_prompt, temperature, max_tokens)
        elif provider in ("anthropic",):
            return self._call_anthropic(prompt, system_prompt, temperature, max_tokens)
        elif provider in ("huggingface",):
            return self._call_huggingface(prompt, system_prompt, temperature, max_tokens)
        elif provider in ("custom",):
            return self._call_custom(prompt, system_prompt, temperature, max_tokens)
        elif provider in ("ollama",):
            return self._call_ollama(prompt, system_prompt, temperature, max_tokens, language)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def _call_google(self, prompt: str, system_prompt: Optional[str],
                     temperature: Optional[float], max_tokens: Optional[int], tools: Optional[list] = None) -> str:
        """Call Google Gemini API with optional tool calling."""
        api_key = os.getenv("GOOGLE_API_KEY", self.settings.HF_TOKEN)
        model_name = self.model
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )

        contents = []
        if system_prompt:
            contents.append({"role": "user", "parts": [{"text": system_prompt}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        data = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature or self.settings.LLM_TEMPERATURE,
                "topP": self.settings.LLM_TOP_P,
                "maxOutputTokens": max_tokens or self.settings.LLM_MAX_TOKENS,
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
            ],
        }
        
        if tools:
            data["tools"] = [{"function_declarations": tools}]

        response = self.client.post(url, json=data)
        if response.status_code == 200:
            result = response.json()
            candidate = result["candidates"][0]
            if "functionCall" in candidate["content"]["parts"][0]:
                return json.dumps(candidate["content"]["parts"][0]["functionCall"])
            return candidate["content"]["parts"][0]["text"]
        else:
            return f"[LLM Error] Google API returned {response.status_code}: {response.text[:200]}"

    def _call_openai(self, prompt: str, system_prompt: Optional[str],
                     temperature: Optional[float], max_tokens: Optional[int]) -> str:
        """Call OpenAI API."""
        api_key = self.settings.OPENAI_API_KEY or self.get_api_key()
        url = "https://api.openai.com/v1/chat/completions"

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        data = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature or self.settings.LLM_TEMPERATURE,
            "max_tokens": max_tokens or self.settings.LLM_MAX_TOKENS,
        }

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        response = self.client.post(url, json=data, headers=headers)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            return f"[LLM Error] OpenAI API returned {response.status_code}: {response.text[:200]}"

    def _call_anthropic(self, prompt: str, system_prompt: Optional[str],
                        temperature: Optional[float], max_tokens: Optional[int]) -> str:
        """Call Anthropic Claude API."""
        api_key = self.settings.ANTHROPIC_API_KEY or self.get_api_key()
        url = "https://api.anthropic.com/v1/messages"

        data = {
            "model": self.model,
            "max_tokens": max_tokens or self.settings.LLM_MAX_TOKENS,
            "temperature": temperature or self.settings.LLM_TEMPERATURE,
            "system": system_prompt or "You are a helpful medical triage assistant.",
            "messages": [{"role": "user", "content": prompt}],
        }

        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        response = self.client.post(url, json=data, headers=headers)
        if response.status_code == 200:
            return response.json()["content"][0]["text"]
        else:
            return f"[LLM Error] Anthropic API returned {response.status_code}: {response.text[:200]}"

    def _call_huggingface(self, prompt: str, system_prompt: Optional[str],
                          temperature: Optional[float], max_tokens: Optional[int]) -> str:
        """Call HuggingFace Inference API."""
        api_key = self.settings.HF_TOKEN
        model_name = self.model
        url = f"https://api-inference.huggingface.co/models/{model_name}"

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        data = {
            "inputs": full_prompt,
            "parameters": {
                "max_new_tokens": max_tokens or self.settings.LLM_MAX_TOKENS,
                "temperature": temperature or self.settings.LLM_TEMPERATURE,
                "top_p": self.settings.LLM_TOP_P,
                "return_full_text": False,
            },
        }

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        response = self.client.post(url, json=data, headers=headers)
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("generated_text", "")
            return str(result)
        else:
            return f"[LLM Error] HF API returned {response.status_code}: {response.text[:200]}"

    def _call_custom(self, prompt: str, system_prompt: Optional[str],
                     temperature: Optional[float], max_tokens: Optional[int]) -> str:
        """Call custom OpenAI-compatible endpoint."""
        base_url = self.settings.LLM_MODEL.split("|")[0] if "|" in self.settings.LLM_MODEL else ""
        model_name = self.model.split("|")[1] if "|" in self.model else self.model
        api_key = os.getenv("CUSTOM_API_KEY", "")

        url = f"{base_url}/chat/completions"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        data = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature or self.settings.LLM_TEMPERATURE,
            "max_tokens": max_tokens or self.settings.LLM_MAX_TOKENS,
        }

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        response = self.client.post(url, json=data, headers=headers)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            return f"[LLM Error] Custom endpoint returned {response.status_code}: {response.text[:200]}"

    def _call_ollama(self, prompt: str, system_prompt: Optional[str],
                     temperature: Optional[float], max_tokens: Optional[int],
                     language: Optional[str] = None) -> str:
        """Call local Ollama API using the generate endpoint."""
        base_url = self.PROVIDER_ENDPOINTS["ollama"]["base_url"]
        url = f"{base_url}/generate"

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        data = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": temperature or self.settings.LLM_TEMPERATURE,
                "num_predict": max_tokens or self.settings.LLM_MAX_TOKENS,
            }
        }

        try:
            logger.info(f"Calling Ollama model '{self.model}' at {url} with LLM_REQUEST_TIMEOUT_SECONDS={self.settings.LLM_REQUEST_TIMEOUT_SECONDS}")
            response = self.client.post(url, json=data, timeout=self.settings.LLM_REQUEST_TIMEOUT_SECONDS)
            if response.status_code == 200:
                try:
                    body = response.json()
                    resp_text = body.get("response", "")
                    if resp_text:
                        logger.info(f"Ollama returned {len(resp_text)} characters")
                        return resp_text
                    else:
                        logger.warning("Ollama returned empty response body")
                        return "[LLM Error] Ollama returned empty response"
                except ValueError as je:
                    logger.error(f"Ollama JSON parse error: {str(je)}, raw response: {response.text[:500]}")
                    return f"[LLM Error] Invalid JSON from Ollama: {str(je)}"
            else:
                logger.error("Ollama non-200 response: %s %s", response.status_code, response.text[:1000])
                return f"[LLM Error] Ollama returned {response.status_code}: {response.text[:300]}"
        except httpx.TimeoutException as e:
            logger.warning("Ollama request timed out: %s", str(e))
            return f"[LLM Error] Ollama request timed out after {self.settings.LLM_REQUEST_TIMEOUT_SECONDS} seconds (model may still be processing)"
        except httpx.ConnectError as e:
            logger.error("Ollama connection error: %s", str(e))
            return f"[LLM Error] Failed to connect to Ollama at localhost:11434. Is Ollama running? Error: {str(e)}"
        except Exception as e:
            logger.exception("Unexpected error calling Ollama")
            return f"[LLM Error] Ollama unknown error: {str(e)}"

    def is_model_available(self) -> bool:
        """Check if the configured model is available."""
        provider = self.provider.lower()
        if provider == "ollama":
            return self._check_ollama_available()
        return True  # Assume cloud APIs are available

    def get_model_info(self) -> dict:
        """Return current model configuration."""
        provider_info = self.PROVIDER_ENDPOINTS.get(self.provider, {})
        return {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.settings.LLM_TEMPERATURE,
            "max_tokens": self.settings.LLM_MAX_TOKENS,
            "endpoint": provider_info.get("description", "Unknown"),
            "base_url": provider_info.get("base_url", ""),
        }
