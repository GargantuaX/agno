import asyncio
import time
from os import getenv
from typing import Any, Dict, List, Optional
from urllib.parse import quote
from uuid import uuid4

import httpx

from agno.media import Image, Video
from agno.tools import Toolkit
from agno.tools.function import ToolResult
from agno.utils.log import log_debug, log_error

YIR_BASE_URL = "https://gateway.yir.ai/v1"

GENERATION_PATHS = {
    "image": "/images/generations",
    "video": "/videos/generations",
}

TERMINAL_FAILURE_STATUSES = {"failed", "cancelled"}

# Status codes worth retrying while polling: the job keeps running server-side.
RETRYABLE_POLL_STATUS_CODES = {429, 500, 502, 503, 504}

# Minimum budget required to start another poll request. Polling stops instead of
# issuing a request that cannot complete before max_wait_time elapses.
MIN_POLL_REQUEST_SECONDS = 1.0


class YirTools(Toolkit):
    """Tools for generating images and videos with Yir (https://yir.ai).

    Yir is an image and video API router: one API key reaches many models, and each job is
    routed to a provider channel for that model. A job is submitted, then polled until it
    reaches a terminal status. Result URLs are short-lived signed links, so download or store
    the files soon after the job succeeds.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = YIR_BASE_URL,
        image_model: str = "google/nano-banana-2",
        video_model: str = "google/veo-3.1-lite-generate-001",
        image_parameters: Optional[Dict[str, Any]] = None,
        video_parameters: Optional[Dict[str, Any]] = None,
        max_cost: Optional[str] = None,
        poll_interval: float = 5,
        max_wait_time: float = 600,
        timeout: int = 30,
        enable_generate_image: bool = True,
        enable_generate_video: bool = True,
        all: bool = False,
        **kwargs,
    ):
        """
        Args:
            api_key: Yir API key. Defaults to the YIR_API_KEY environment variable.
            base_url: Yir API base URL.
            image_model: Default model id for image generation. See https://yir.ai/models.
            video_model: Default model id for video generation. See https://yir.ai/models.
            image_parameters: Model parameters sent with every image job, such as {"aspect_ratio": "16:9"}.
                Omitted parameters take the model's published default.
            video_parameters: Model parameters sent with every video job, such as {"duration": 8}.
                Omitted parameters take the model's published default.
            max_cost: Optional cap on each job's charge in USD, as a decimal string such as "0.50".
            poll_interval: Seconds to wait between job status checks.
            max_wait_time: Maximum seconds to wait for a job to finish.
            timeout: Timeout in seconds for each HTTP request.
        """
        self.api_key = api_key or getenv("YIR_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.image_model = image_model
        self.video_model = video_model
        self.image_parameters = image_parameters or {}
        self.video_parameters = video_parameters or {}
        self.max_cost = max_cost
        self.poll_interval = poll_interval
        self.max_wait_time = max_wait_time
        self.request_timeout = timeout

        if not self.api_key:
            log_error("YIR_API_KEY not set. Please set the YIR_API_KEY environment variable.")

        tools: List[Any] = []
        async_tools: List[Any] = []
        if all or enable_generate_image:
            tools.append(self.generate_image)
            async_tools.append((self.agenerate_image, "generate_image"))
        if all or enable_generate_video:
            tools.append(self.generate_video)
            async_tools.append((self.agenerate_video, "generate_video"))

        super().__init__(name="yir_tools", tools=tools, async_tools=async_tools, timeout=timeout, **kwargs)

    @property
    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _job_url(self, job_id: str) -> str:
        return f"{self.base_url}/jobs/{quote(job_id, safe='')}"

    def _build_request(self, kind: str, prompt: str, model: Optional[str]) -> Dict[str, Any]:
        if kind == "image":
            model_id = model or self.image_model
            parameters = dict(self.image_parameters)
        else:
            model_id = model or self.video_model
            parameters = dict(self.video_parameters)
        body: Dict[str, Any] = {
            "model": model_id,
            "input": {"type": "text", "prompt": prompt},
            "parameters": parameters,
        }
        if self.max_cost:
            body["max_cost"] = self.max_cost
        return body

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        # Errors arrive as {"error": {"code", "message", ...}, "request_id"}.
        try:
            error = response.json().get("error") or {}
        except ValueError:
            error = {}
        code = error.get("code")
        message = error.get("message") or f"HTTP {response.status_code}"
        return f"{code}: {message}" if code else message

    @staticmethod
    def _job_error_message(job: Dict[str, Any]) -> str:
        error = job.get("error") or {}
        code = error.get("code")
        message = error.get("message") or job.get("status") or "unknown error"
        return f"{code}: {message}" if code else message

    @staticmethod
    def _result_files(job: Dict[str, Any]) -> List[Dict[str, Any]]:
        result = job.get("result") or {}
        return [f for f in result.get("files") or [] if f.get("url")]

    def _build_result(self, kind: str, prompt: str, job: Dict[str, Any]) -> ToolResult:
        status = job.get("status")
        job_id = job.get("id")
        if status in TERMINAL_FAILURE_STATUSES:
            return ToolResult(content=f"Failed to generate {kind}: {self._job_error_message(job)} (job {job_id})")

        files = self._result_files(job)
        if not files:
            return ToolResult(content=f"Failed to generate {kind}: No result files returned (job {job_id})")

        urls = [f["url"] for f in files]
        urls_text = ", ".join(urls)
        content = f"Generated {len(files)} {kind}(s) successfully (job {job_id}): {urls_text}"
        if kind == "image":
            images = [
                Image(id=str(uuid4()), url=f["url"], mime_type=f.get("media_type"), original_prompt=prompt)
                for f in files
            ]
            return ToolResult(content=content, images=images)
        videos = [
            Video(
                id=str(uuid4()),
                url=f["url"],
                mime_type=f.get("media_type"),
                width=f.get("width"),
                height=f.get("height"),
                original_prompt=prompt,
            )
            for f in files
        ]
        return ToolResult(content=content, videos=videos)

    def _generate(self, kind: str, prompt: str, model: Optional[str]) -> ToolResult:
        if not self.api_key:
            return ToolResult(content="Please set the YIR_API_KEY")
        if not prompt or not prompt.strip():
            return ToolResult(content="Please provide a prompt")

        body = self._build_request(kind, prompt, model)
        # Yir requires an idempotency key on every submission; a retry with the same key never creates a second job.
        headers = {**self._headers, "Idempotency-Key": str(uuid4())}

        try:
            response = httpx.post(
                f"{self.base_url}{GENERATION_PATHS[kind]}",
                headers=headers,
                json=body,
                timeout=self.request_timeout,
            )
            if response.is_error:
                return ToolResult(content=f"Failed to generate {kind}: {self._error_message(response)}")
            job = response.json()
            job_id = job.get("id")
            if not job_id:
                return ToolResult(content=f"Failed to generate {kind}: No job ID returned")

            deadline = time.monotonic() + self.max_wait_time
            while True:
                status = job.get("status")
                if status == "succeeded" or status in TERMINAL_FAILURE_STATUSES:
                    return self._build_result(kind, prompt, job)

                remaining = deadline - time.monotonic()
                if remaining < MIN_POLL_REQUEST_SECONDS:
                    break
                log_debug(f"Yir job {job_id} is {status}")
                time.sleep(min(self.poll_interval, remaining))

                remaining = deadline - time.monotonic()
                if remaining < MIN_POLL_REQUEST_SECONDS:
                    break
                poll = httpx.get(
                    self._job_url(job_id),
                    headers=self._headers,
                    timeout=min(self.request_timeout, remaining),
                )
                if poll.status_code in RETRYABLE_POLL_STATUS_CODES:
                    log_debug(f"Yir job {job_id} status check returned {poll.status_code}, retrying")
                    continue
                if poll.is_error:
                    return ToolResult(content=f"Failed to check {kind} job {job_id}: {self._error_message(poll)}")
                job = poll.json()

            return ToolResult(
                content=f"{kind.capitalize()} job {job_id} did not finish within {self.max_wait_time} seconds"
            )
        except Exception as e:
            log_error(f"Yir {kind} generation failed: {e}")
            return ToolResult(content=f"Error generating {kind}: {e}")

    async def _agenerate(self, kind: str, prompt: str, model: Optional[str]) -> ToolResult:
        if not self.api_key:
            return ToolResult(content="Please set the YIR_API_KEY")
        if not prompt or not prompt.strip():
            return ToolResult(content="Please provide a prompt")

        body = self._build_request(kind, prompt, model)
        # Yir requires an idempotency key on every submission; a retry with the same key never creates a second job.
        headers = {**self._headers, "Idempotency-Key": str(uuid4())}

        try:
            async with httpx.AsyncClient(timeout=self.request_timeout) as client:
                response = await client.post(f"{self.base_url}{GENERATION_PATHS[kind]}", headers=headers, json=body)
                if response.is_error:
                    return ToolResult(content=f"Failed to generate {kind}: {self._error_message(response)}")
                job = response.json()
                job_id = job.get("id")
                if not job_id:
                    return ToolResult(content=f"Failed to generate {kind}: No job ID returned")

                deadline = time.monotonic() + self.max_wait_time
                while True:
                    status = job.get("status")
                    if status == "succeeded" or status in TERMINAL_FAILURE_STATUSES:
                        return self._build_result(kind, prompt, job)

                    remaining = deadline - time.monotonic()
                    if remaining < MIN_POLL_REQUEST_SECONDS:
                        break
                    log_debug(f"Yir job {job_id} is {status}")
                    await asyncio.sleep(min(self.poll_interval, remaining))

                    remaining = deadline - time.monotonic()
                    if remaining < MIN_POLL_REQUEST_SECONDS:
                        break
                    poll = await client.get(
                        self._job_url(job_id),
                        headers=self._headers,
                        timeout=min(self.request_timeout, remaining),
                    )
                    if poll.status_code in RETRYABLE_POLL_STATUS_CODES:
                        log_debug(f"Yir job {job_id} status check returned {poll.status_code}, retrying")
                        continue
                    if poll.is_error:
                        return ToolResult(content=f"Failed to check {kind} job {job_id}: {self._error_message(poll)}")
                    job = poll.json()

            return ToolResult(
                content=f"{kind.capitalize()} job {job_id} did not finish within {self.max_wait_time} seconds"
            )
        except Exception as e:
            log_error(f"Yir {kind} generation failed: {e}")
            return ToolResult(content=f"Error generating {kind}: {e}")

    def generate_image(self, prompt: str, model: Optional[str] = None) -> ToolResult:
        """Generate an image from a text prompt with Yir.

        Args:
            prompt: Text description of the image to generate.
            model: Optional Yir model id, such as "openai/gpt-image-2", to use instead of the default image model.

        Returns:
            ToolResult: The generated image(s) and a message with their URLs.
        """
        return self._generate("image", prompt, model)

    async def agenerate_image(self, prompt: str, model: Optional[str] = None) -> ToolResult:
        """Generate an image from a text prompt with Yir.

        Args:
            prompt: Text description of the image to generate.
            model: Optional Yir model id, such as "openai/gpt-image-2", to use instead of the default image model.

        Returns:
            ToolResult: The generated image(s) and a message with their URLs.
        """
        return await self._agenerate("image", prompt, model)

    def generate_video(self, prompt: str, model: Optional[str] = None) -> ToolResult:
        """Generate a video from a text prompt with Yir.

        Args:
            prompt: Text description of the video to generate.
            model: Optional Yir model id, such as "bytedance/seedance-2.0-fast", to use instead of the default video model.

        Returns:
            ToolResult: The generated video(s) and a message with their URLs.
        """
        return self._generate("video", prompt, model)

    async def agenerate_video(self, prompt: str, model: Optional[str] = None) -> ToolResult:
        """Generate a video from a text prompt with Yir.

        Args:
            prompt: Text description of the video to generate.
            model: Optional Yir model id, such as "bytedance/seedance-2.0-fast", to use instead of the default video model.

        Returns:
            ToolResult: The generated video(s) and a message with their URLs.
        """
        return await self._agenerate("video", prompt, model)
