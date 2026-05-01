import asyncio
import re
from typing import Any

import aiohttp

import astrbot.api.message_components as Comp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.all import AstrMessageEvent
from astrbot.api.event import filter
from astrbot.api.star import Context, Star, register
from astrbot.core.message.message_event_result import MessageChain


@register(
    "AstrBotPluginQwen2Img",
    "WZL0813",
    "qwen2API 图片生成工具",
    "1.0.1",
    "https://github.com/WZL0813/astrbot_plugin_qwen2img",
)
class AstrBotPluginQwen2Img(Star):
    HTTP_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
    IMAGE_SIZE_PATTERN = re.compile(r"^(\d{3,4})[xX*](\d{3,4})$")

    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self._session: aiohttp.ClientSession | None = None

    def _get_float_conf(
        self,
        key: str,
        default: float,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> float:
        value = self.config.get(key, default)
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = default

        if min_value is not None:
            number = max(min_value, number)
        if max_value is not None:
            number = min(max_value, number)
        return number

    def _get_int_conf(
        self,
        key: str,
        default: int,
        min_value: int | None = None,
        max_value: int | None = None,
    ) -> int:
        value = self.config.get(key, default)
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default

        if min_value is not None:
            number = max(min_value, number)
        if max_value is not None:
            number = min(max_value, number)
        return number

    @classmethod
    def _normalize_image_size(cls, value: str, default: str) -> str:
        if not value:
            return default

        matched = cls.IMAGE_SIZE_PATTERN.match(value.strip())
        if not matched:
            return default

        width = int(matched.group(1))
        height = int(matched.group(2))
        if width < 256 or width > 2048 or height < 256 or height > 2048:
            return default

        return f"{width}x{height}"

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={"User-Agent": "astrbot_plugin_qwen2img/1.0.0"}
            )
        return self._session

    async def _request_json_with_retry(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_payload: dict[str, Any] | None = None,
        action_name: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        timeout_sec = self._get_float_conf("request_timeout_sec", 120, 30, 300)
        retry_count = self._get_int_conf("request_retry_count", 2, 0, 5)
        max_attempts = retry_count + 1

        for attempt in range(1, max_attempts + 1):
            try:
                session = await self._get_session()
                async with session.request(
                    method,
                    url,
                    headers=headers,
                    json=json_payload,
                    timeout=aiohttp.ClientTimeout(total=timeout_sec),
                ) as resp:
                    if (
                        resp.status in self.HTTP_RETRYABLE_STATUS
                        and attempt < max_attempts
                    ):
                        logger.warning(
                            "[%s] attempt %s/%s got retryable status %s",
                            action_name,
                            attempt,
                            max_attempts,
                            resp.status,
                        )
                        await asyncio.sleep(min(0.8 * attempt, 3.0))
                        continue

                    if resp.status != 200:
                        err_text = await resp.text()
                        logger.error(
                            "[%s] HTTP %s: %s",
                            action_name,
                            resp.status,
                            err_text[:300],
                            exc_info=True,
                        )
                        return None, f"HTTP {resp.status}: {err_text[:120]}"

                    return await resp.json(), None

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if attempt < max_attempts:
                    logger.warning(
                        "[%s] attempt %s/%s failed, retrying: %s",
                        action_name,
                        attempt,
                        max_attempts,
                        e,
                    )
                    await asyncio.sleep(min(0.8 * attempt, 3.0))
                    continue
                logger.error("[%s] request failed: %s", action_name, e, exc_info=True)
                return None, str(e)
            except Exception as e:
                logger.error("[%s] unexpected error: %s", action_name, e, exc_info=True)
                return None, str(e)

        return None, "request failed after retries"

    @filter.llm_tool(name="draw_image_qwen2")
    async def draw_image(self, event: AstrMessageEvent, prompt: str):
        """Generate an image using qwen2API.

        Args:
            prompt(string): Text prompt for image generation.
        """
        prompt = (prompt or "").strip()
        if not prompt:
            await event.send(MessageChain().message("❌ 请提供图片描述"))
            return "用户未提供图片描述"

        await event.send(MessageChain().message("🎨 正在绘制中..."))

        base_url = str(self.config.get("qwen2api_base_url", "http://127.0.0.1:7860")).strip().rstrip("/")
        api_key = str(self.config.get("api_key", "")).strip() or "YOUR_API_KEY"
        model = str(self.config.get("model", "dall-e-3")).strip()

        raw_size = str(self.config.get("image_size", "1024x1024")).strip()
        size = self._normalize_image_size(raw_size, "1024x1024")

        n = self._get_int_conf("image_n", 1, 1, 4)

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": n,
            "size": size,
            "response_format": "url",
        }

        result, error = await self._request_json_with_retry(
            "POST",
            f"{base_url}/v1/images/generations",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            json_payload=payload,
            action_name="draw_image_qwen2",
        )

        if error or not result:
            await event.send(MessageChain().message("❌ 文生图请求失败，请查看日志"))
            return f"文生图请求失败: {error or 'unknown error'}"

        data = result.get("data") if isinstance(result, dict) else None
        if isinstance(data, list) and data:
            for img_item in data[:n]:
                image_url = img_item.get("url")
                if image_url:
                    await event.send(
                        MessageChain()
                        .message("✨ 文生图完成：\n")
                        .at(event.get_sender_name(), event.get_sender_id())
                        .url_image(image_url)
                    )
            return f"文生图成功，提示词: {prompt}"

        logger.error("draw_image_qwen2 returned unexpected payload: %s", result)
        await event.send(MessageChain().message("❌ 未获取到生成图片，请查看日志"))
        return f"文生图返回异常: {result}"

    async def terminate(self):
        if self._session and not self._session.closed:
            await self._session.close()
            logger.info("AstrBotPluginQwen2Img session closed.")