from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NoReturn
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
import numpy.typing as npt
import simplejpeg
import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from policy_inference_spec.client_helpers import (
    DEFAULT_PREDICT_URL,
    _emit_server_error_verbatim,
    _log_server_config,
    _summarize_server_payload,
    policy_ws_url,
)
from policy_inference_spec.codec import deserialize_from_msgpack, encode_image, serialize_to_msgpack
from policy_inference_spec.hardware_model import (
    DEFAULT_HARDWARE_MODEL,
    validate_wire_inference_request_frame,
    validate_wire_inference_response,
    validate_wire_intervention_request_frame,
)
from policy_inference_spec.protocol import (
    ACCEPTS_IMAGE_RESOLUTIONS_KEY,
    ACTION_KEY,
    CHUNK_ID_KEY,
    CLIENT_ID_HEADER,
    DONE_KEY,
    DONE_REASON_KEY,
    ENDPOINT_DONE,
    ENDPOINT_INTERVENTION,
    ENDPOINT_KEY,
    IMAGE_RESOLUTIONS_KEY,
    INFERENCE_TIME_KEY,
    JOINT_STATE_KEY,
    OBSERVATION_HISTORY_KEY,
    OBSERVATION_HISTORY_VALUES_KEY,
    POLICY_ID_KEY,
    PREV_SKIPPED_ACTION_START_KEY,
    Q_VALUE_KEY,
    REWARD_KEY,
    RL_ENABLED_KEY,
    STATUS_KEY,
    SUBTASK_KEY,
    TASK_KEY,
    ImageResolutions,
    ServerFeature,
    ServerHandshake,
    parse_image_resolutions,
)

LOGGER = logging.getLogger(__name__)


def _validate_done_reason(*, done: bool, done_reason: str | None) -> str | None:
    if done:
        assert isinstance(done_reason, str) and done_reason.strip(), (
            "done_reason must be a non-empty str when done=True"
        )
        return done_reason.strip()
    assert done_reason is None, "done_reason must be None when done=False"
    return None


def _wire_image_to_hwc_uint8(value: Any) -> npt.NDArray[np.uint8]:
    if isinstance(value, bytes):
        return np.ascontiguousarray(simplejpeg.decode_jpeg(value)).astype(np.uint8, copy=False)
    assert isinstance(value, np.ndarray), f"image value must be bytes or ndarray, got {type(value)}"
    if value.ndim == 4:
        assert value.shape[0] == 1, f"JPEG transport only supports batch size 1, got shape {value.shape}"
        value = value[0]
    assert value.ndim == 3, f"JPEG transport expects HWC or BHWC arrays, got shape {value.shape}"
    assert value.shape[-1] == 3, f"JPEG transport expects channel-last RGB arrays, got shape {value.shape}"
    assert value.dtype == np.uint8, f"JPEG transport expects uint8 arrays, got {value.dtype}"
    return np.ascontiguousarray(value)


@dataclass(frozen=True)
class RemotePolicyPrediction:
    actions_d: npt.NDArray[np.float32]
    total_latency_ms: float
    policy_id: str
    chunk_id: str
    rl_enabled: bool | None = None
    q_value: float | None = None
    server_latency_ms: float | None = None


class InferenceServiceRestartedError(RuntimeError):
    pass


class RemotePolicyClient:
    _LATENCY_LOG_INTERVAL_S = 60.0

    def __init__(
        self,
        predict_url: str,
        *,
        client_id: str | None = None,
        policy_auth_headers: dict[str, str] | None = None,
    ) -> None:
        self.predict_url = policy_ws_url(predict_url)
        self.client_id = uuid.uuid4().hex if client_id is None else client_id
        assert self.client_id and not any(character.isspace() for character in self.client_id), (
            "client_id must be non-empty and contain no whitespace"
        )
        self._policy_auth_headers = policy_auth_headers or {}
        self._lock = asyncio.Lock()
        self.downloading_policy_id: str | None = None
        self._ws: Any = None
        self._server_config: ServerHandshake | None = None
        self._image_resolutions: dict[str, ImageResolutions] = {}
        self._connected_url: str | None = None
        self._latency_window_started_at_s: float | None = None
        self._latency_total_ms: list[float] = []
        self._latency_server_ms: list[float | None] = []

    async def __aenter__(self) -> RemotePolicyClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._close_ws()

    async def update_connection(
        self,
        *,
        predict_url: str,
        policy_auth_headers: dict[str, str] | None = None,
    ) -> None:
        self.predict_url = policy_ws_url(predict_url)
        self._policy_auth_headers = policy_auth_headers or {}
        await self._close_ws()

    def _headers(self) -> list[tuple[str, str]]:
        assert all(key.lower() != CLIENT_ID_HEADER for key in self._policy_auth_headers), (
            "pass client_id separately from policy_auth_headers"
        )
        return [(CLIENT_ID_HEADER, self.client_id), *self._policy_auth_headers.items()]

    async def warmup(self, configuration: Mapping[str, Any]) -> None:
        parsed = urlsplit(self.predict_url)
        scheme = "https" if parsed.scheme == "wss" else "http"
        url = urlunsplit((scheme, parsed.netloc, "/warmup", "", ""))
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            response = await client.post(url, json=dict(configuration))
            response.raise_for_status()

    def _encode_wire_frame_images(self, wire_frame: dict[str, Any]) -> dict[str, Any]:
        adapted = dict(wire_frame)
        for key, value in wire_frame.items():
            if key == OBSERVATION_HISTORY_KEY:
                assert isinstance(value, dict), f"{OBSERVATION_HISTORY_KEY} must be dict"
                history = {feature_key: dict(sequence) for feature_key, sequence in value.items()}
                for feature_key, sequence in history.items():
                    if feature_key == JOINT_STATE_KEY:
                        continue
                    values = sequence[OBSERVATION_HISTORY_VALUES_KEY]
                    assert isinstance(values, list), f"{OBSERVATION_HISTORY_KEY}[{feature_key!r}] values must be list"
                    sequence[OBSERVATION_HISTORY_VALUES_KEY] = [
                        image_value
                        if isinstance(image_value, bytes)
                        else encode_image(_wire_image_to_hwc_uint8(image_value), jpeg_quality=75).data
                        for image_value in values
                    ]
                adapted[key] = history
                continue
            if not key.startswith("observation/") or key == JOINT_STATE_KEY or isinstance(value, bytes):
                continue
            image = _wire_image_to_hwc_uint8(value)
            field = encode_image(image, jpeg_quality=75)
            assert field.codec == "jpeg", f"{key} must use jpeg transport"
            adapted[key] = field.data
        return adapted

    async def _ensure_ws(self) -> None:
        uri = self.predict_url
        if self._ws is not None and self._connected_url == uri and not self._socket_closed():
            return
        if self._ws is not None:
            await self._close_ws()
        async with self._lock:
            self._ws = await websockets.connect(uri, additional_headers=self._headers(), compression=None)
            self._connected_url = uri
            first = await self._ws.recv()
        assert isinstance(first, bytes), type(first)
        server_config_payload = deserialize_from_msgpack(first)
        assert isinstance(server_config_payload, dict), "ServerConfig must be a dict"
        self._server_config = ServerHandshake.from_payload(server_config_payload)
        _log_server_config(self._server_config)

    def _socket_closed(self) -> bool:
        return isinstance(self._ws, ClientConnection) and self._ws.close_code is not None

    async def _close_ws(self) -> None:
        self._log_latency_summary(force=True)
        async with self._lock:
            ws, self._ws = self._ws, None
            self._server_config = None
            self._image_resolutions.clear()
            self._connected_url = None
            if ws is not None:
                await ws.close()

    def _log_latency_summary(self, *, force: bool = False, now_s: float | None = None) -> None:
        if not self._latency_total_ms:
            return
        if self._latency_window_started_at_s is None:
            self._latency_window_started_at_s = now_s if now_s is not None else time.monotonic()
        elapsed_s = (now_s if now_s is not None else time.monotonic()) - self._latency_window_started_at_s
        if not force and elapsed_s < self._LATENCY_LOG_INTERVAL_S:
            return
        total = np.array(self._latency_total_ms, dtype=np.float64)
        reported = [
            (total_ms, server_ms)
            for total_ms, server_ms in zip(self._latency_total_ms, self._latency_server_ms, strict=True)
            if server_ms is not None
        ]
        server_mean = "n/a"
        network_mean = "n/a"
        if reported:
            split = np.array(reported, dtype=np.float64)
            server_mean = f"{split[:, 1].mean():.1f}ms"
            network_mean = f"{(split[:, 0] - split[:, 1]).mean():.1f}ms"
        LOGGER.info(
            "Inference latency stats: n=%d window=%.0fs mean=%.1fms min=%.1fms p50=%.1fms p95=%.1fms max=%.1fms server_mean=%s network_mean=%s server_n=%d",
            total.size,
            elapsed_s,
            float(total.mean()),
            float(total.min()),
            float(np.percentile(total, 50)),
            float(np.percentile(total, 95)),
            float(total.max()),
            server_mean,
            network_mean,
            len(reported),
        )
        self._latency_window_started_at_s = now_s if now_s is not None else time.monotonic()
        self._latency_total_ms.clear()
        self._latency_server_ms.clear()

    def _record_latency(
        self, *, total_latency_ms: float, server_latency_ms: float | None, now_s: float | None = None
    ) -> None:
        if self._latency_window_started_at_s is None:
            self._latency_window_started_at_s = now_s if now_s is not None else time.monotonic()
        self._latency_total_ms.append(total_latency_ms)
        self._latency_server_ms.append(server_latency_ms)
        self._log_latency_summary(now_s=now_s)

    @staticmethod
    def _close_code(exc: ConnectionClosed) -> int | None:
        if exc.rcvd is not None:
            return exc.rcvd.code
        if exc.sent is not None:
            return exc.sent.code
        return None

    async def _handle_disconnect(self, exc: ConnectionClosed | OSError) -> NoReturn:
        await self._close_ws()
        if isinstance(exc, ConnectionClosed) and self._close_code(exc) == 1012:
            raise InferenceServiceRestartedError("Inference service restarted during prediction") from exc
        raise exc

    async def supports_server_feature(self, feature: str | ServerFeature) -> bool:
        await self._ensure_ws()
        assert self._server_config is not None
        return self._server_config.supports(feature)

    def image_resolutions(self, policy_id: str) -> ImageResolutions | None:
        """Image sizes the connected server last reported for this policy, or None if it has not reported any.

        Forgotten on disconnect, so callers should connect first, e.g. with `supports_server_feature()`. Cameras
        missing from the result have no preferred size. The caller resizes; `predict()` sends images as given.
        """
        if self._socket_closed():
            return None
        resolutions = self._image_resolutions.get(policy_id)
        return None if resolutions is None else dict(resolutions)

    async def predict(
        self,
        wire_frame: dict[str, Any],
        *,
        chunk_id: str | None = None,
        reward: float | None = None,
        done: bool = False,
        done_reason: str | None = None,
        prev_skipped_action_start: int | None = None,
    ) -> RemotePolicyPrediction:
        done_reason = _validate_done_reason(done=done, done_reason=done_reason)
        if chunk_id is None:
            chunk_id = uuid.uuid4().hex
        try:
            await self._ensure_ws()
            assert self._server_config is not None
            wire_frame = self._encode_wire_frame_images(wire_frame)
            wire_frame[CHUNK_ID_KEY] = chunk_id
            if self._server_config.supports(ServerFeature.POLICY_IMAGE_RESOLUTIONS):
                wire_frame[ACCEPTS_IMAGE_RESOLUTIONS_KEY] = True
            if reward is not None:
                if self._server_config.supports(ServerFeature.REWARDS):
                    wire_frame[REWARD_KEY] = float(reward)
                else:
                    LOGGER.warning(
                        "Dropping reward because server does not advertise %s support", ServerFeature.REWARDS
                    )
            if prev_skipped_action_start is not None:
                wire_frame[PREV_SKIPPED_ACTION_START_KEY] = int(prev_skipped_action_start)
            if done:
                if self._server_config.supports(ServerFeature.REWARDS):
                    wire_frame[DONE_KEY] = True
                    wire_frame[DONE_REASON_KEY] = done_reason
                else:
                    LOGGER.warning("Dropping done because server does not advertise %s support", ServerFeature.REWARDS)
            validate_wire_inference_request_frame(wire_frame)
            payload = serialize_to_msgpack(wire_frame)
            start_time_ns = time.monotonic_ns()
            async with self._lock:
                assert self._ws is not None
                await self._ws.send(payload)
                try:
                    while True:
                        response_raw = await self._ws.recv()
                        if isinstance(response_raw, str):
                            _emit_server_error_verbatim(response_raw)
                            raise AssertionError("unexpected text response from inference server")
                        result = deserialize_from_msgpack(response_raw)
                        _emit_server_error_verbatim(result)
                        assert isinstance(result, dict), f"unexpected response type {type(result)}"
                        response_chunk_id = result.get(CHUNK_ID_KEY, chunk_id)
                        if response_chunk_id == chunk_id:
                            if "error" in result:
                                raise AssertionError(f"Inference server: {result['error']}")
                            status = result.get(STATUS_KEY)
                            if (
                                CHUNK_ID_KEY in result
                                and ACTION_KEY not in result
                                and status in ("downloading", "loading")
                            ):
                                policy_id = result.get(POLICY_ID_KEY)
                                assert isinstance(policy_id, str) and policy_id, "Missing progress policy ID"
                                self.downloading_policy_id = policy_id if status == "downloading" else None
                                continue
                            break
                        LOGGER.warning(
                            "Draining stale response: expected chunk_id=%s, got %s",
                            chunk_id,
                            response_chunk_id,
                        )
                finally:
                    self.downloading_policy_id = None
            end_time_ns = time.monotonic_ns()
        except (ConnectionClosed, OSError) as exc:
            await self._handle_disconnect(exc)

        total_latency_ms = (end_time_ns - start_time_ns) / 1e6
        try:
            validate_wire_inference_response(result)
        except AssertionError as exc:
            LOGGER.error("Malformed inference response: %s", _summarize_server_payload(result))
            raise AssertionError(f"{exc}") from exc
        actions = result[ACTION_KEY]
        infer_raw = result.get(INFERENCE_TIME_KEY)
        server_latency_ms: float | None = None
        if infer_raw is not None:
            assert isinstance(infer_raw, (int, float)), f"{INFERENCE_TIME_KEY} must be numeric"
            if math.isfinite(infer_raw):
                server_latency_ms = float(infer_raw)
        policy_id_used = str(result.get("policy_id", ""))
        if IMAGE_RESOLUTIONS_KEY in result:
            self._image_resolutions[policy_id_used] = parse_image_resolutions(
                result[IMAGE_RESOLUTIONS_KEY], camera_names=DEFAULT_HARDWARE_MODEL.cameras
            )
        rl_enabled_raw = result.get(RL_ENABLED_KEY)
        rl_enabled = bool(rl_enabled_raw) if rl_enabled_raw is not None else None
        q_value_raw = result.get(Q_VALUE_KEY)
        if q_value_raw is not None:
            assert isinstance(q_value_raw, (int, float)), f"{Q_VALUE_KEY} must be numeric"
        q_value = float(q_value_raw) if isinstance(q_value_raw, (int, float)) else None
        self._record_latency(total_latency_ms=total_latency_ms, server_latency_ms=server_latency_ms)

        actions_d = np.array(actions, dtype=np.float32)
        return RemotePolicyPrediction(
            actions_d=actions_d,
            total_latency_ms=total_latency_ms,
            server_latency_ms=server_latency_ms,
            policy_id=policy_id_used,
            chunk_id=chunk_id,
            rl_enabled=rl_enabled,
            q_value=q_value,
        )

    async def record_human_intervention(
        self,
        wire_frame: dict[str, Any],
        *,
        reward: float | None = None,
        done: bool = False,
        done_reason: str | None = None,
        task: str | None = None,
        subtask: str | None = None,
        action_chunk_hd: npt.NDArray[np.float32],
        prev_skipped_action_start: int | None = None,
    ) -> dict[str, Any]:
        """Record an intervention chunk.

        `prev_skipped_action_start` is retrospective and marks where the
        previous chunk stopped executing before this request.
        """
        done_reason = _validate_done_reason(done=done, done_reason=done_reason)
        try:
            await self._ensure_ws()
            assert self._server_config is not None
            assert self._server_config.supports(ServerFeature.HUMAN_INTERVENTIONS), (
                f"server does not advertise {ServerFeature.HUMAN_INTERVENTIONS} support"
            )
            wire_frame = self._encode_wire_frame_images(wire_frame)
            wire_frame[ENDPOINT_KEY] = ENDPOINT_INTERVENTION
            wire_frame[ACTION_KEY] = np.asarray(action_chunk_hd, dtype=np.float32)
            if task is not None:
                wire_frame[TASK_KEY] = str(task)
            if subtask is not None:
                wire_frame[SUBTASK_KEY] = str(subtask)
            if prev_skipped_action_start is not None:
                wire_frame[PREV_SKIPPED_ACTION_START_KEY] = int(prev_skipped_action_start)
            if reward is not None:
                wire_frame[REWARD_KEY] = float(reward)
            if done:
                wire_frame[DONE_KEY] = True
                wire_frame[DONE_REASON_KEY] = done_reason
            validate_wire_intervention_request_frame(wire_frame)
            payload = serialize_to_msgpack(wire_frame)
            async with self._lock:
                assert self._ws is not None
                await self._ws.send(payload)
                response_raw = await self._ws.recv()
        except (ConnectionClosed, OSError) as exc:
            await self._handle_disconnect(exc)

        if isinstance(response_raw, str):
            _emit_server_error_verbatim(response_raw)
            raise AssertionError("unexpected text response from inference server")
        result = deserialize_from_msgpack(response_raw)
        _emit_server_error_verbatim(result)
        assert isinstance(result, dict), f"unexpected response type {type(result)}"
        assert "error" not in result, f"unexpected error payload: {_summarize_server_payload(result)}"
        return result

    async def mark_episode_done(self, done_reason: str) -> None:
        validated_done_reason = _validate_done_reason(done=True, done_reason=done_reason)
        assert validated_done_reason is not None
        # Flag the most recent inference event on the server as terminal without sending a new
        # observation. Only meaningful over the existing connection: a reconnect would yield a new
        # client_id with no recorded events, so skip when the socket is already closed.
        if self._ws is None:
            return
        try:
            async with self._lock:
                if self._ws is None:
                    return
                await self._ws.send(
                    serialize_to_msgpack({ENDPOINT_KEY: ENDPOINT_DONE, DONE_REASON_KEY: validated_done_reason})
                )
                await self._ws.recv()
        except (ConnectionClosed, OSError) as exc:
            await self._close_ws()
            LOGGER.warning("Failed to mark episode done; connection closed: %s", exc)


__all__ = [
    "DEFAULT_PREDICT_URL",
    "InferenceServiceRestartedError",
    "RemotePolicyClient",
    "RemotePolicyPrediction",
    "policy_ws_url",
]
