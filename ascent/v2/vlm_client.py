"""OpenAI-compatible vLLM client for Qwen2.5-VL-7B-Instruct (text + multimodal)."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import requests
from PIL import Image


ImageInput = Union[Image.Image, np.ndarray, bytes, str]


def to_pil_rgb(img: ImageInput) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return Image.fromarray(arr, mode="L").convert("RGB")
        return Image.fromarray(arr[:, :, :3], mode="RGB")
    if isinstance(img, (bytes, bytearray)):
        return Image.open(io.BytesIO(img)).convert("RGB")
    if isinstance(img, str):
        return Image.open(img).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(img)}")


def encode_image_data_url(
    img: ImageInput,
    fmt: str = "JPEG",
    quality: int = 90,
    max_side: Optional[int] = None,
) -> str:
    pil = to_pil_rgb(img)
    if max_side is not None and max(pil.size) > max_side:
        scale = max_side / float(max(pil.size))
        new_size = (max(1, int(round(pil.width * scale))), max(1, int(round(pil.height * scale))))
        pil = pil.resize(new_size, Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS)
    buf = io.BytesIO()
    save_kwargs: Dict[str, Any] = {"format": fmt}
    if fmt.upper() == "JPEG":
        save_kwargs["quality"] = quality
    pil.save(buf, **save_kwargs)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{b64}"


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort extraction of a JSON object from raw model text."""
    if not text:
        return None
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


class V2VLMClient:
    """HTTP client for vLLM OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        timeout: float = 30.0,
        api_key: str = "EMPTY",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.api_key = api_key
        self._session = requests.Session()

    def is_healthy(self, timeout: float = 3.0) -> bool:
        try:
            r = self._session.get(f"{self.base_url}/models", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    def chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[Sequence[ImageInput]] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        max_image_side: Optional[int] = 1280,
    ) -> str:
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if images:
            content: List[Dict[str, Any]] = []
            for img in images:
                data_url = encode_image_data_url(img, fmt="JPEG", quality=92, max_side=max_image_side)
                content.append({"type": "image_url", "image_url": {"url": data_url}})
            content.append({"type": "text", "text": prompt})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        try:
            resp = self._session.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            print(f"[V2VLMClient] request failed: {exc}")
            return "-1"
