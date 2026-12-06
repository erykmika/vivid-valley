import json

import pytest
import requests

import nvidia_api
from game_config import BASE_MAP, MAP_EXAMPLES, MAP_FRAME
from map_generator import (
    BaseMapGenerator,
    HardcodedMapGenerator,
    LLMMapGenerator,
    parse_map_response,
    validate_base_map,
)
from nvidia_api import NvidiaAPIConnector


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


class FakeConnector:
    def __init__(self, responses, is_configured=True):
        self.responses = iter(responses)
        self.is_configured = is_configured
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def model_response(candidate):
    return json.dumps({"map": candidate})


def test_hardcoded_and_llm_generators_share_the_base_type():
    assert isinstance(HardcodedMapGenerator(), BaseMapGenerator)
    assert isinstance(LLMMapGenerator(FakeConnector([])), BaseMapGenerator)
    assert HardcodedMapGenerator().generate() == BASE_MAP


def test_all_example_maps_satisfy_map_rules():
    for example in MAP_EXAMPLES:
        assert validate_base_map(example) == example


def test_parse_map_response_accepts_fenced_json():
    content = f"```json\n{model_response(BASE_MAP)}\n```"

    assert parse_map_response(content) == BASE_MAP


@pytest.mark.parametrize(
    ("candidate", "message"),
    [
        (BASE_MAP[:-1], "exactly 15 rows"),
        (
            tuple(
                row.replace(".", "x", 1) if i == 1 else row
                for i, row in enumerate(BASE_MAP)
            ),
            "outside the allowed set",
        ),
        (MAP_FRAME, "interior non-walkable areas"),
    ],
)
def test_validate_base_map_rejects_invalid_maps(candidate, message):
    with pytest.raises(ValueError, match=message):
        validate_base_map(candidate)


def test_llm_generator_uses_hardcoded_map_without_api_key(caplog):
    connector = FakeConnector([], is_configured=False)

    assert LLMMapGenerator(connector).generate() == BASE_MAP
    assert connector.prompts == []
    assert "NVIDIA_API_KEY is missing" in caplog.text


def test_llm_generator_retries_invalid_map_with_correction_feedback():
    invalid_map = list(BASE_MAP)
    invalid_map[4] = invalid_map[4][:-1]
    connector = FakeConnector(
        [model_response(invalid_map), model_response(BASE_MAP)]
    )

    assert LLMMapGenerator(connector).generate() == BASE_MAP
    assert len(connector.prompts) == 2
    assert "row 5: 19 tiles" in connector.prompts[1]
    assert (
        "replace each interior '.' with exactly one tile character"
        in connector.prompts[0]
    )
    assert "Never insert or delete characters" in connector.prompts[0]
    assert "only these four characters" in connector.prompts[0]
    assert (
        "Validation failed: Each map row must contain exactly 20 tiles"
        in connector.prompts[1]
    )
    assert "Repair the map to fix every reported issue" in connector.prompts[1]
    assert json.dumps({"map": MAP_FRAME}, indent=2) in connector.prompts[0]
    assert "at least four interior non-walkable tiles" in connector.prompts[0]
    for example in MAP_EXAMPLES:
        assert json.dumps({"map": example}, indent=2) in connector.prompts[0]


def test_llm_generator_retry_explains_invalid_tile():
    invalid_map = list(BASE_MAP)
    invalid_map[2] = invalid_map[2].replace(".", "x", 1)
    connector = FakeConnector(
        [model_response(invalid_map), model_response(BASE_MAP)]
    )

    assert LLMMapGenerator(connector).generate() == BASE_MAP
    assert (
        "Validation failed: Map contains a tile outside the allowed set."
        in connector.prompts[1]
    )


def test_llm_generator_falls_back_after_api_failure():
    connector = FakeConnector([requests.exceptions.ConnectionError("network unavailable")])

    assert LLMMapGenerator(connector).generate() == BASE_MAP


def test_nvidia_connector_sends_authenticated_completion_request(monkeypatch):
    response_body = {
        "choices": [{"message": {"content": model_response(BASE_MAP)}}]
    }
    posted_requests = []

    def fake_post(url, **kwargs):
        posted_requests.append((url, kwargs))
        return FakeResponse(response_body)

    monkeypatch.setattr(nvidia_api.requests, "post", fake_post)
    connector = NvidiaAPIConnector(api_key="test-key")

    assert connector.complete("generate a map") == model_response(BASE_MAP)
    url, request_kwargs = posted_requests[0]
    request_body = request_kwargs["json"]
    assert url == nvidia_api.NVIDIA_API_URL
    assert request_body["model"] == nvidia_api.NVIDIA_MODEL
    assert request_kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert request_body["messages"][0]["content"] == "generate a map"
    assert request_kwargs["timeout"] == 60
