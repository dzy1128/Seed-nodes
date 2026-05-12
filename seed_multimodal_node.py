import base64
import io
import json
import mimetypes
import os
import tempfile
import time

import numpy as np
import requests
from PIL import Image

try:
    import folder_paths
except Exception:  # pragma: no cover - 在非 ComfyUI 环境下做兜底
    folder_paths = None


MODEL_OPTIONS = [
    "Doubao-Seed-2.0-pro",
    "Doubao-Seed-2.0-lite",
    "Doubao-Seed-2.0-mini",
    "Doubao-Seed-2.0-Code",
]

MODEL_CANDIDATES = {
    "Doubao-Seed-2.0-pro": [
        "doubao-seed-2-0-pro-260215",
        "doubao-seed-2.0-pro",
    ],
    "Doubao-Seed-2.0-lite": [
        "doubao-seed-2-0-lite-260215",
        "doubao-seed-2.0-lite",
    ],
    "Doubao-Seed-2.0-mini": [
        "doubao-seed-2-0-mini-260215",
        "doubao-seed-2.0-mini",
    ],
    "Doubao-Seed-2.0-Code": [
        "doubao-seed-2-0-code-preview-260215",
        "doubao-seed-code-preview-251028",
        "doubao-seed-2.0-code",
        "doubao-seed-code",
    ],
}

DEFAULT_SYSTEM_PROMPT = (
    "你是 Doubao-Seed 多模态助手。"
    "当用户提供图片或视频时，你需要先准确理解内容，再根据用户要求完成分析、描述、提取或创作。"
    "当用户只提供文本时，你直接根据指令进行内容生成。"
    "除非用户明确要求其他语言，否则请使用简体中文回答。"
)

DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_TIMEOUT = 300


def _get_temp_dir():
    if folder_paths is not None:
        try:
            return folder_paths.get_temp_directory()
        except Exception:
            pass
    return tempfile.gettempdir()


def _normalize_base_url(base_url):
    return base_url.rstrip("/")


def _safe_json_dumps(data):
    return json.dumps(data, ensure_ascii=False, indent=2)


def _guess_mime_type(file_path, default_mime):
    mime_type, _ = mimetypes.guess_type(file_path)
    return mime_type or default_mime


class DoubaoSeedMultimodal:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_OPTIONS, {"default": "Doubao-Seed-2.0-lite"}),
                "system_prompt": (
                    "STRING",
                    {
                        "default": DEFAULT_SYSTEM_PROMPT,
                        "multiline": True,
                    },
                ),
                "user_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.3,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                    },
                ),
                "max_completion_tokens": (
                    "INT",
                    {
                        "default": 4096,
                        "min": 1,
                        "max": 131072,
                        "step": 8,
                    },
                ),
                "timeout": (
                    "INT",
                    {
                        "default": DEFAULT_TIMEOUT,
                        "min": 1,
                        "max": 3600,
                        "step": 1,
                    },
                ),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "image_detail": (
                    ["auto", "high", "low"],
                    {"default": "auto"},
                ),
            },
            "optional": {
                "image": ("IMAGE",),
                "video": ("VIDEO",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "log")
    FUNCTION = "run"
    CATEGORY = "Seed"

    def _tensor_to_image_data_url(self, tensor, image_detail):
        if tensor is None:
            return None, {}

        if len(tensor.shape) == 4:
            tensor = tensor[0]

        image_np = (tensor.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        image = Image.fromarray(image_np)
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGB")
        elif image.mode == "RGBA":
            image = image.convert("RGB")

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        data_url = f"data:image/png;base64,{base64.b64encode(image_bytes).decode('utf-8')}"
        metadata = {
            "mime_type": "image/png",
            "bytes": len(image_bytes),
            "width": image.width,
            "height": image.height,
            "detail": image_detail,
        }
        return data_url, metadata

    def _video_to_data_url(self, video):
        if video is None:
            return None, {}

        temp_dir = _get_temp_dir()
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".mp4",
                dir=temp_dir,
                delete=False,
            ) as temp_file:
                temp_path = temp_file.name

            video.save_to(temp_path)

            with open(temp_path, "rb") as f:
                video_bytes = f.read()

            mime_type = _guess_mime_type(temp_path, "video/mp4")
            data_url = f"data:{mime_type};base64,{base64.b64encode(video_bytes).decode('utf-8')}"
            metadata = {
                "mime_type": mime_type,
                "bytes": len(video_bytes),
            }

            if hasattr(video, "get_dimensions"):
                try:
                    width, height = video.get_dimensions()
                    metadata["width"] = width
                    metadata["height"] = height
                except Exception:
                    pass

            return data_url, metadata
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    def _build_content(self, user_prompt, image=None, video=None, image_detail="auto"):
        content = []
        media_stats = {
            "image": None,
            "video": None,
        }

        if image is not None:
            image_url, image_meta = self._tensor_to_image_data_url(image, image_detail)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url,
                        "detail": image_detail,
                    },
                }
            )
            media_stats["image"] = image_meta

        if video is not None:
            video_url, video_meta = self._video_to_data_url(video)
            content.append(
                {
                    "type": "video_url",
                    "video_url": {
                        "url": video_url,
                    },
                }
            )
            media_stats["video"] = video_meta

        final_user_prompt = (user_prompt or "").strip()
        if not final_user_prompt and (image is not None or video is not None):
            final_user_prompt = "请详细分析输入内容，并按系统提示完成回答。"

        if final_user_prompt:
            content.append(
                {
                    "type": "text",
                    "text": final_user_prompt,
                }
            )

        if not content:
            raise ValueError("请至少提供一张图片、一段视频或一段用户提示词。")

        return content, final_user_prompt, media_stats

    def _build_payload(
        self,
        model_id,
        system_prompt,
        content,
        temperature,
        max_completion_tokens,
        enable_thinking,
    ):
        messages = []
        if (system_prompt or "").strip():
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt.strip(),
                }
            )
        messages.append(
            {
                "role": "user",
                "content": content,
            }
        )

        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            "thinking": {
                "type": "enabled" if enable_thinking else "disabled",
            },
        }
        return payload

    def _extract_error(self, response):
        try:
            data = response.json()
        except Exception:
            return f"HTTP {response.status_code}: {response.text}"

        if isinstance(data, dict):
            if isinstance(data.get("error"), dict):
                error = data["error"]
                error_type = error.get("type", "")
                error_code = error.get("code", "")
                error_message = error.get("message", "")
                return f"HTTP {response.status_code}: {error_type} {error_code} {error_message}".strip()

            code = data.get("code", "")
            message = data.get("message", "")
            error = data.get("error", "")
            return f"HTTP {response.status_code}: {code} {message or error}".strip()

        return f"HTTP {response.status_code}: {response.text}"

    def _is_model_resolution_error(self, status_code, error_message):
        if status_code not in (400, 403, 404):
            return False

        lowered = error_message.lower()
        keywords = [
            "invalidname",
            "invalid model",
            "model name is invalid",
            "unsupportedmodel",
            "does not support",
            "not support the coding plan",
            "service not open",
            "subscription",
        ]
        return any(keyword in lowered for keyword in keywords)

    def _post_chat_completions(self, url, api_key, payload, timeout):
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        return response

    def _request_with_model_fallback(
        self,
        base_url,
        api_key,
        display_model,
        system_prompt,
        content,
        temperature,
        max_completion_tokens,
        timeout,
        enable_thinking,
    ):
        chat_url = f"{_normalize_base_url(base_url)}/chat/completions"
        candidates = MODEL_CANDIDATES[display_model]
        attempt_logs = []
        last_error = None

        for model_id in candidates:
            payload = self._build_payload(
                model_id=model_id,
                system_prompt=system_prompt,
                content=content,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                enable_thinking=enable_thinking,
            )
            response = self._post_chat_completions(chat_url, api_key, payload, timeout)

            if response.ok:
                return response.json(), model_id, attempt_logs

            error_message = self._extract_error(response)
            attempt_logs.append(f"模型候选 {model_id} 调用失败: {error_message}")
            last_error = error_message

            if not self._is_model_resolution_error(response.status_code, error_message):
                raise RuntimeError(error_message)

        raise RuntimeError(last_error or "模型调用失败，且没有可用的候选模型。")

    def _extract_output(self, response_data):
        choices = response_data.get("choices") or []
        if not choices:
            raise RuntimeError(f"API 返回中未找到 choices 字段：{_safe_json_dumps(response_data)}")

        message = choices[0].get("message") or {}
        content = self._normalize_message_text(message.get("content", ""))
        reasoning_content = self._normalize_message_text(message.get("reasoning_content", ""))
        finish_reason = choices[0].get("finish_reason", "")
        usage = response_data.get("usage") or {}

        return {
            "content": content,
            "reasoning_content": reasoning_content,
            "finish_reason": finish_reason,
            "usage": usage,
            "id": response_data.get("id", ""),
            "model": response_data.get("model", ""),
        }

    def _normalize_message_text(self, value):
        if isinstance(value, str):
            return value

        if isinstance(value, list):
            text_parts = []
            for item in value:
                if isinstance(item, str):
                    text_parts.append(item)
                    continue

                if not isinstance(item, dict):
                    continue

                if isinstance(item.get("text"), str):
                    text_parts.append(item["text"])
                    continue

                if item.get("type") in ("output_text", "text") and isinstance(item.get("content"), str):
                    text_parts.append(item["content"])

            return "\n".join(part for part in text_parts if part)

        return str(value) if value is not None else ""

    def run(
        self,
        model,
        system_prompt,
        user_prompt,
        temperature,
        max_completion_tokens,
        timeout,
        enable_thinking,
        image_detail,
        image=None,
        video=None,
    ):
        start_time = time.time()
        api_key = os.environ.get("ARK_API_KEY", "").strip()
        base_url = os.environ.get("ARK_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL

        if not api_key:
            return (
                "",
                "错误：未检测到 ARK_API_KEY 环境变量，请先配置火山方舟 API Key。",
            )

        try:
            content, final_user_prompt, media_stats = self._build_content(
                user_prompt=user_prompt,
                image=image,
                video=video,
                image_detail=image_detail,
            )

            response_data, resolved_model_id, attempt_logs = self._request_with_model_fallback(
                base_url=base_url,
                api_key=api_key,
                display_model=model,
                system_prompt=system_prompt,
                content=content,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                timeout=timeout,
                enable_thinking=enable_thinking,
            )

            output = self._extract_output(response_data)
            elapsed = time.time() - start_time

            log_lines = [
                "Doubao Seed Multimodal",
                f"显示模型: {model}",
                f"实际模型: {resolved_model_id}",
                f"响应模型: {output['model'] or resolved_model_id}",
                f"接口地址: {_normalize_base_url(base_url)}/chat/completions",
                f"图片输入: {'有' if media_stats['image'] else '无'}",
                f"视频输入: {'有' if media_stats['video'] else '无'}",
                f"用户提示词: {final_user_prompt if final_user_prompt else '(空)'}",
                f"温度: {temperature}",
                f"最大输出 Token: {max_completion_tokens}",
                f"超时: {timeout}s",
                f"深度思考: {'开启' if enable_thinking else '关闭'}",
            ]

            if media_stats["image"]:
                log_lines.append(
                    "图片信息: "
                    f"{media_stats['image'].get('width', '?')}x{media_stats['image'].get('height', '?')}, "
                    f"{media_stats['image'].get('bytes', 0) / 1024:.1f} KB, "
                    f"detail={media_stats['image'].get('detail', image_detail)}"
                )

            if media_stats["video"]:
                size_mb = media_stats["video"].get("bytes", 0) / (1024 * 1024)
                width = media_stats["video"].get("width", "?")
                height = media_stats["video"].get("height", "?")
                log_lines.append(
                    f"视频信息: {width}x{height}, {size_mb:.2f} MB, {media_stats['video'].get('mime_type', 'video/mp4')}"
                )

            if attempt_logs:
                log_lines.append("候选模型回退日志:")
                log_lines.extend(attempt_logs)

            if output["reasoning_content"]:
                log_lines.append("思考链: 已返回 reasoning_content")

            usage = output["usage"]
            if usage:
                log_lines.append(
                    "Token 用量: "
                    f"prompt={usage.get('prompt_tokens', 'N/A')}, "
                    f"completion={usage.get('completion_tokens', 'N/A')}, "
                    f"total={usage.get('total_tokens', 'N/A')}"
                )

            log_lines.extend(
                [
                    f"响应 ID: {output['id'] or 'N/A'}",
                    f"完成原因: {output['finish_reason'] or 'N/A'}",
                    f"耗时: {elapsed:.2f}s",
                ]
            )

            return output["content"], "\n".join(log_lines)
        except Exception as e:
            elapsed = time.time() - start_time
            return (
                "",
                f"错误：{str(e)}\n耗时: {elapsed:.2f}s",
            )


NODE_CLASS_MAPPINGS = {
    "DoubaoSeedMultimodal": DoubaoSeedMultimodal,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DoubaoSeedMultimodal": "Doubao Seed Multimodal",
}
