from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close

from policy_inference_spec.client import RemotePolicyClient
from policy_inference_spec.codec import deserialize_from_msgpack, serialize_to_msgpack
from policy_inference_spec.hardware_model import (
    DEFAULT_HARDWARE_MODEL,
    server_handshake_for_hardware_model,
    validate_wire_inference_request_frame,
    validate_wire_inference_response,
)
from policy_inference_spec.protocol import (
    ACCEPTS_IMAGE_RESOLUTIONS_KEY,
    ACTION_KEY,
    IMAGE_RESOLUTIONS_KEY,
    JOINT_STATE_KEY,
    MODEL_ID_KEY,
    POLICY_ID_KEY,
    SUBTASK_KEY,
    TASK_KEY,
    ServerFeature,
    ServerHandshake,
)
from server.minimal import EXAMPLE_IMAGE_RESOLUTIONS, EXAMPLE_POLICY_ID, run_example_server

HEAD, LEFT, RIGHT = DEFAULT_HARDWARE_MODEL.cameras
SIZES = {HEAD: [384, 672], LEFT: [384, 640], RIGHT: [384, 640]}
PARSED = {HEAD: (384, 672), LEFT: (384, 640), RIGHT: (384, 640)}


def _frame() -> dict[str, Any]:
    return {
        JOINT_STATE_KEY: np.zeros(DEFAULT_HARDWARE_MODEL.state_dim, dtype=np.float32),
        TASK_KEY: "",
        SUBTASK_KEY: "",
        MODEL_ID_KEY: "",
        **{f"observation/{camera}": np.zeros((8, 8, 3), dtype=np.uint8) for camera in DEFAULT_HARDWARE_MODEL.cameras},
    }


def _response(policy_id: str | None, sizes: Any = None) -> dict[str, Any]:
    response: dict[str, Any] = {ACTION_KEY: np.zeros((1, DEFAULT_HARDWARE_MODEL.action_dim), dtype=np.float32)}
    if policy_id is not None:
        response[POLICY_ID_KEY] = policy_id
    if sizes is not None:
        response[IMAGE_RESOLUTIONS_KEY] = sizes
    return response


def _handshake(*features: ServerFeature) -> dict[str, Any]:
    return server_handshake_for_hardware_model(server_features=features).to_payload()


def _socket(*messages: dict[str, Any]) -> MagicMock:
    return MagicMock(
        recv=AsyncMock(side_effect=[serialize_to_msgpack(message) for message in messages]),
        send=AsyncMock(),
        close=AsyncMock(),
    )


async def test_client_remembers_sizes_per_policy_until_disconnect() -> None:
    smaller = {HEAD: [360, 640]}
    feature = ServerFeature.POLICY_IMAGE_RESOLUTIONS
    first = _socket(_handshake(feature), _response("a", SIZES), _response("b", smaller), _response("a"))
    second = _socket(_handshake(feature), _response("a", smaller))
    client = RemotePolicyClient("ws://policy.test/ws")
    with patch("policy_inference_spec.client.websockets.connect", AsyncMock(side_effect=[first, second])):
        assert client.image_resolutions("a") is None
        await client.predict(_frame())
        assert client.image_resolutions("a") == PARSED
        assert client.image_resolutions("b") is None

        await client.predict(_frame())
        assert client.image_resolutions("b") == {HEAD: (360, 640)}
        await client.predict(_frame())
        assert client.image_resolutions("a") == PARSED

        await client.update_connection(predict_url="ws://other.test/ws")
        assert client.image_resolutions("a") is None
        await client.predict(_frame())
        assert client.image_resolutions("a") == {HEAD: (360, 640)}
        await client.aclose()

    for call in first.send.await_args_list:
        assert deserialize_from_msgpack(call.args[0])[ACCEPTS_IMAGE_RESOLUTIONS_KEY] is True


@pytest.mark.parametrize("error", [ConnectionClosedError(None, None), ConnectionClosedOK(Close(1000, ""), None)])
async def test_disconnect_forgets_sizes_and_renegotiates_on_the_next_request(error: Exception) -> None:
    first = _socket(_handshake(ServerFeature.POLICY_IMAGE_RESOLUTIONS), _response("a", SIZES))
    second = _socket(_handshake(), _response("a"))
    async with RemotePolicyClient("ws://policy.test/ws") as client:
        with patch("policy_inference_spec.client.websockets.connect", AsyncMock(side_effect=[first, second])):
            await client.predict(_frame())
            assert client.image_resolutions("a") == PARSED
            first.recv.side_effect = error
            with pytest.raises(type(error)):
                await client.predict(_frame())
            assert client.image_resolutions("a") is None
            await client.predict(_frame())
            assert ACCEPTS_IMAGE_RESOLUTIONS_KEY not in deserialize_from_msgpack(second.send.await_args.args[0])


async def test_idle_client_stops_reporting_sizes_when_the_server_closes() -> None:
    async with run_example_server(server_features=(ServerFeature.POLICY_IMAGE_RESOLUTIONS,)) as url:
        client = RemotePolicyClient(url)
        await client.predict(_frame())
        assert client.image_resolutions(EXAMPLE_POLICY_ID) == EXAMPLE_IMAGE_RESOLUTIONS
    await client._ws.wait_closed()
    assert client.image_resolutions(EXAMPLE_POLICY_ID) is None
    await client.aclose()


async def test_client_does_not_send_flag_to_server_without_the_feature() -> None:
    socket = _socket(_handshake(ServerFeature.REWARDS), _response("a"))
    client = RemotePolicyClient("ws://policy.test/ws")
    with patch("policy_inference_spec.client.websockets.connect", AsyncMock(return_value=socket)):
        await client.predict(_frame())
        await client.aclose()
    assert ACCEPTS_IMAGE_RESOLUTIONS_KEY not in deserialize_from_msgpack(socket.send.await_args.args[0])


@pytest.mark.parametrize("advertised", [True, False])
async def test_example_server_reports_sizes_only_when_advertised(advertised: bool) -> None:
    features = (ServerFeature.POLICY_IMAGE_RESOLUTIONS,) if advertised else ()
    async with run_example_server(server_features=features) as url, RemotePolicyClient(url) as client:
        await client.predict(_frame())
        expected = EXAMPLE_IMAGE_RESOLUTIONS if advertised else None
        assert client.image_resolutions(EXAMPLE_POLICY_ID) == expected


async def test_example_server_does_not_send_sizes_to_clients_that_did_not_ask() -> None:
    async with run_example_server(server_features=(ServerFeature.POLICY_IMAGE_RESOLUTIONS,)) as url:
        async with RemotePolicyClient(url) as client:
            await client._ensure_ws()
            await client._ws.send(serialize_to_msgpack(client._encode_wire_frame_images(_frame())))
            response = deserialize_from_msgpack(await client._ws.recv())
    assert IMAGE_RESOLUTIONS_KEY not in response


@pytest.mark.parametrize(
    ("policy_id", "sizes", "message"),
    [
        (None, SIZES, "requires a non-empty policy_id"),
        ("a", {}, "non-empty mapping"),
        ("a", [[384, 672]], "non-empty mapping"),
        ("a", {"images/other": [384, 672]}, "unknown camera"),
        ("a", {HEAD: [384]}, "must be \\[height, width\\]"),
        ("a", {HEAD: [384, 0]}, "positive ints"),
        ("a", {HEAD: [384.0, 672]}, "positive ints"),
        ("a", {HEAD: [True, 672]}, "positive ints"),
    ],
)
def test_response_rejects_invalid_sizes(policy_id: str | None, sizes: Any, message: str) -> None:
    with pytest.raises(AssertionError, match=message):
        validate_wire_inference_response(_response(policy_id, sizes))


def test_request_rejects_non_bool_flag() -> None:
    with pytest.raises(AssertionError, match="must be bool"):
        validate_wire_inference_request_frame({**_frame(), ACCEPTS_IMAGE_RESOLUTIONS_KEY: 1})


def test_legacy_handshake_can_include_or_omit_a_shared_image_resolution() -> None:
    payload = server_handshake_for_hardware_model(include_image_resolution=True).to_payload()
    assert payload["image_resolution"] == [360, 640]
    assert ServerHandshake.from_payload(payload).image_resolution == (360, 640)
    assert "image_resolution" not in server_handshake_for_hardware_model(include_image_resolution=False).to_payload()
