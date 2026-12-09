from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from agno import __version__ as AGNO_VERSION
from agno.tools.yir import YirTools

JOB_URL = "https://gateway.yir.ai/v1/jobs/job_123"


def _response(data, status_code=200, method="GET"):
    request = httpx.Request(method, "https://example.com")
    return httpx.Response(status_code, json=data, request=request)


def _job(status, files=None, error=None):
    job = {"id": "job_123", "object": "job", "status": status, "model": "google/nano-banana-2", "error": error}
    if files is not None:
        job["result"] = {"availability": "available", "files": files}
    return job


IMAGE_FILE = {"url": "https://cdn.example.com/image.png", "media_type": "image/png", "expires_at": 1}
VIDEO_FILE = {
    "url": "https://cdn.example.com/video.mp4",
    "media_type": "video/mp4",
    "width": 1280,
    "height": 720,
    "expires_at": 1,
}


def test_init_registers_sync_and_async_tools():
    tools = YirTools(api_key="test-key")

    assert set(tools.functions) == {"generate_image", "generate_video"}
    assert set(tools.async_functions) == {"generate_image", "generate_video"}


def test_init_reads_api_key_from_env():
    with patch.dict("os.environ", {"YIR_API_KEY": "env-key"}):
        tools = YirTools()

    assert tools.api_key == "env-key"


def test_enable_flags_select_tools():
    tools = YirTools(api_key="test-key", enable_generate_video=False)

    assert set(tools.functions) == {"generate_image"}


def test_generate_image_polls_until_succeeded():
    tools = YirTools(api_key="test-key", poll_interval=0, max_wait_time=10)
    created = _response(_job("queued"), status_code=202, method="POST")
    running = _response(_job("running"))
    succeeded = _response(_job("succeeded", files=[IMAGE_FILE]))

    with (
        patch("agno.tools.yir.httpx.post", return_value=created) as mock_post,
        patch("agno.tools.yir.httpx.get", side_effect=[running, succeeded]) as mock_get,
        patch("agno.tools.yir.time.sleep") as mock_sleep,
    ):
        result = tools.generate_image("A red fox in the snow")

    assert result.images is not None
    assert result.images[0].url == "https://cdn.example.com/image.png"
    assert result.images[0].mime_type == "image/png"
    assert result.images[0].original_prompt == "A red fox in the snow"
    assert "job_123" in result.content

    post_args, post_kwargs = mock_post.call_args
    assert post_args[0] == "https://gateway.yir.ai/v1/images/generations"
    assert post_kwargs["json"] == {
        "model": "google/nano-banana-2",
        "input": {"type": "text", "prompt": "A red fox in the snow"},
        "parameters": {},
    }
    assert post_kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert post_kwargs["headers"]["Idempotency-Key"]
    assert post_kwargs["headers"]["User-Agent"] == f"agno/{AGNO_VERSION}"
    assert mock_get.call_count == 2
    assert mock_get.call_args.args[0] == JOB_URL
    assert mock_sleep.call_count == 2


def test_generate_video_sends_model_parameters_and_max_cost():
    tools = YirTools(
        api_key="test-key",
        video_parameters={"duration": 8, "aspect_ratio": "9:16"},
        max_cost="0.50",
        poll_interval=0,
    )
    created = _response(_job("queued"), status_code=202, method="POST")
    succeeded = _response(_job("succeeded", files=[VIDEO_FILE]))

    with (
        patch("agno.tools.yir.httpx.post", return_value=created) as mock_post,
        patch("agno.tools.yir.httpx.get", return_value=succeeded),
        patch("agno.tools.yir.time.sleep"),
    ):
        result = tools.generate_video("A paper boat on a lake", model="bytedance/seedance-2.0-fast")

    assert result.videos is not None
    assert result.videos[0].url == "https://cdn.example.com/video.mp4"
    assert (result.videos[0].width, result.videos[0].height) == (1280, 720)
    post_args, post_kwargs = mock_post.call_args
    assert post_args[0] == "https://gateway.yir.ai/v1/videos/generations"
    assert post_kwargs["json"] == {
        "model": "bytedance/seedance-2.0-fast",
        "input": {"type": "text", "prompt": "A paper boat on a lake"},
        "parameters": {"duration": 8, "aspect_ratio": "9:16"},
        "max_cost": "0.50",
    }


def test_generate_image_surfaces_job_failure():
    tools = YirTools(api_key="test-key", poll_interval=0)
    created = _response(_job("queued"), status_code=202, method="POST")
    failed = _response(
        _job("failed", error={"code": "YIR_CONTENT_REJECTED", "message": "Prompt rejected", "retryable": False})
    )

    with (
        patch("agno.tools.yir.httpx.post", return_value=created),
        patch("agno.tools.yir.httpx.get", return_value=failed),
        patch("agno.tools.yir.time.sleep"),
    ):
        result = tools.generate_image("Rejected prompt")

    assert result.content == "Failed to generate image: YIR_CONTENT_REJECTED: Prompt rejected (job job_123)"
    assert result.images is None


def test_generate_image_surfaces_api_error():
    tools = YirTools(api_key="test-key")
    error = _response(
        {"error": {"code": "YIR_INSUFFICIENT_BALANCE", "message": "Add funds", "retryable": False}},
        status_code=402,
        method="POST",
    )

    with patch("agno.tools.yir.httpx.post", return_value=error), patch("agno.tools.yir.httpx.get") as mock_get:
        result = tools.generate_image("A red fox")

    assert result.content == "Failed to generate image: YIR_INSUFFICIENT_BALANCE: Add funds"
    mock_get.assert_not_called()


def test_generate_image_retries_transient_poll_errors():
    tools = YirTools(api_key="test-key", poll_interval=0, max_wait_time=10)
    created = _response(_job("queued"), status_code=202, method="POST")
    unavailable = _response({"error": {"code": "YIR_TEMPORARILY_UNAVAILABLE", "message": "busy"}}, status_code=503)
    succeeded = _response(_job("succeeded", files=[IMAGE_FILE]))

    with (
        patch("agno.tools.yir.httpx.post", return_value=created),
        patch("agno.tools.yir.httpx.get", side_effect=[unavailable, succeeded]),
        patch("agno.tools.yir.time.sleep"),
    ):
        result = tools.generate_image("A red fox")

    assert result.images is not None


def test_generate_image_requires_api_key_and_prompt():
    with patch.dict("os.environ", {}, clear=True):
        assert YirTools().generate_image("A red fox").content == "Please set the YIR_API_KEY"
    assert YirTools(api_key="test-key").generate_image("  ").content == "Please provide a prompt"


def test_generate_video_never_polls_past_max_wait_time():
    tools = YirTools(api_key="test-key", poll_interval=5, max_wait_time=10, timeout=30)
    created = _response(_job("queued"), status_code=202, method="POST")
    running = _response(_job("running"))

    clock = {"now": 100.0}
    sleeps = []

    def fake_get(*args, **kwargs):
        # The status request itself consumes most of the remaining budget.
        clock["now"] += 4.0
        return running

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds

    with (
        patch("agno.tools.yir.httpx.post", return_value=created),
        patch("agno.tools.yir.httpx.get", side_effect=fake_get) as mock_get,
        patch("agno.tools.yir.time.monotonic", side_effect=lambda: clock["now"]),
        patch("agno.tools.yir.time.sleep", side_effect=fake_sleep),
    ):
        result = tools.generate_video("A very slow render")

    assert result.content == "Video job job_123 did not finish within 10 seconds"
    # The last sleep leaves one second for the final status request instead of sleeping through it.
    assert sleeps == [5, 0]
    assert mock_get.call_count == 2
    # The status request timeout is capped by the remaining budget.
    assert [c.kwargs["timeout"] for c in mock_get.call_args_list] == [5, 1]


def test_generate_image_polls_once_when_poll_interval_equals_max_wait_time():
    tools = YirTools(api_key="test-key", poll_interval=5, max_wait_time=5)
    created = _response(_job("queued"), status_code=202, method="POST")
    succeeded = _response(_job("succeeded", files=[IMAGE_FILE]))

    clock = {"now": 100.0}

    def fake_sleep(seconds):
        clock["now"] += seconds

    with (
        patch("agno.tools.yir.httpx.post", return_value=created),
        patch("agno.tools.yir.httpx.get", return_value=succeeded) as mock_get,
        patch("agno.tools.yir.time.monotonic", side_effect=lambda: clock["now"]),
        patch("agno.tools.yir.time.sleep", side_effect=fake_sleep),
    ):
        result = tools.generate_image("A red fox")

    assert result.images is not None
    assert mock_get.call_count == 1


def test_generate_image_resubmits_with_same_idempotency_key_after_transport_error():
    tools = YirTools(api_key="test-key", poll_interval=0)
    created = _response(_job("succeeded", files=[IMAGE_FILE]), status_code=202, method="POST")

    with patch("agno.tools.yir.httpx.post", side_effect=[httpx.ReadTimeout("lost"), created]) as mock_post:
        result = tools.generate_image("A red fox")

    assert result.images is not None
    keys = [c.kwargs["headers"]["Idempotency-Key"] for c in mock_post.call_args_list]
    assert len(keys) == 2
    assert keys[0] == keys[1]


def test_generate_image_retries_poll_transport_errors():
    tools = YirTools(api_key="test-key", poll_interval=0, max_wait_time=10)
    created = _response(_job("queued"), status_code=202, method="POST")
    succeeded = _response(_job("succeeded", files=[IMAGE_FILE]))

    with (
        patch("agno.tools.yir.httpx.post", return_value=created),
        patch("agno.tools.yir.httpx.get", side_effect=[httpx.ConnectError("reset"), succeeded]),
        patch("agno.tools.yir.time.sleep"),
    ):
        result = tools.generate_image("A red fox")

    assert result.images is not None


def test_api_key_is_stripped_and_masked_in_errors():
    tools = YirTools(api_key=" secret-key\n")

    assert tools.api_key == "secret-key"
    with patch("agno.tools.yir.httpx.post", side_effect=ValueError("bad header Bearer secret-key")):
        result = tools.generate_image("A red fox")

    assert "secret-key" not in result.content
    assert "***" in result.content


def test_empty_max_cost_is_sent_not_dropped():
    tools = YirTools(api_key="test-key", max_cost="")

    assert tools._build_request("image", "A red fox", None)["max_cost"] == ""


async def test_agenerate_image_polls_until_succeeded():
    tools = YirTools(api_key="test-key", poll_interval=0, max_wait_time=10)
    client = MagicMock()
    client.post = AsyncMock(return_value=_response(_job("queued"), status_code=202, method="POST"))
    client.get = AsyncMock(side_effect=[_response(_job("running")), _response(_job("succeeded", files=[IMAGE_FILE]))])
    client_factory = MagicMock()
    client_factory.return_value.__aenter__.return_value = client
    client_factory.return_value.__aexit__.return_value = False

    with (
        patch("agno.tools.yir.httpx.AsyncClient", client_factory),
        patch("agno.tools.yir.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        result = await tools.agenerate_image("A red fox in the snow")

    assert result.images is not None
    assert result.images[0].url == "https://cdn.example.com/image.png"
    assert client.post.await_args.args[0] == "https://gateway.yir.ai/v1/images/generations"
    assert client.get.await_count == 2
    assert client.get.await_args.args[0] == JOB_URL
    assert mock_sleep.await_count == 2


async def test_agenerate_video_surfaces_job_failure():
    tools = YirTools(api_key="test-key", poll_interval=0)
    client = MagicMock()
    client.post = AsyncMock(return_value=_response(_job("queued"), status_code=202, method="POST"))
    client.get = AsyncMock(
        return_value=_response(
            _job("failed", error={"code": "YIR_EXECUTION_FAILED", "message": "All routes failed", "retryable": True})
        )
    )
    client_factory = MagicMock()
    client_factory.return_value.__aenter__.return_value = client
    client_factory.return_value.__aexit__.return_value = False

    with (
        patch("agno.tools.yir.httpx.AsyncClient", client_factory),
        patch("agno.tools.yir.asyncio.sleep", new_callable=AsyncMock),
    ):
        result = await tools.agenerate_video("A paper boat on a lake")

    assert result.content == "Failed to generate video: YIR_EXECUTION_FAILED: All routes failed (job job_123)"
    assert result.videos is None
