# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 text, TML tools, images and cached continuations through native TP4 serving.

Set FLARE_RUN_CUDA_TESTS=1 and FLARE_INKLING2_TEST_URL to an exported core
running with flare run, concurrency of at least eight, 4096- or 8192-token
prefill and vision. Prompts that cross a prefill chunk scale with the chunk
size the service reports.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import urllib.error
import urllib.request

import pytest

from .test_minimax_m3 import answer, image


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("FLARE_INKLING2_TEST_URL"),
    reason="requires a native Inkling 2 TP4 service",
)


@pytest.fixture(scope="module", params=[None, "none"], ids=["default-effort", "zero-effort"])
def service(request):
    url = os.environ["FLARE_INKLING2_TEST_URL"].rstrip("/")
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]
    assert "inkling" in model["id"].lower(), model
    assert model["flare"]["max_concurrency"] >= 8
    chunk = model["flare"]["prefill_chunk_size"]
    assert chunk in (4096, 8192)
    assert "image" in model["flare"]["input_modalities"]

    def ask(content, **options):
        body = dict(model=model["id"], messages=[dict(role="user", content=content)],
                    seed=1234, max_tokens=1024, return_token_ids=True)
        if request.param is not None:
            body["reasoning_effort"] = request.param
        body.update(options)
        http_request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                              {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(http_request, timeout=600) as response:
                if body.get("stream"):
                    events = []
                    for line in response:
                        if line.startswith(b"data: "):
                            payload = line.removeprefix(b"data: ").strip()
                            if payload == b"[DONE]":
                                return events
                            events.append(json.loads(payload))
                    pytest.fail("stream ended without [DONE]")
                result = json.load(response)
        except urllib.error.HTTPError as error:
            pytest.fail(f"HTTP {error.code}: {error.read().decode()}")
        choice = result["choices"][0]
        assert choice["finish_reason"] in ("stop", "tool_calls"), result
        assert result["usage"]["completion_tokens"] == len(choice["token_ids"])
        return result

    ask.chunk = chunk
    return ask


def test_text_and_eight_concurrent_requests(service):
    assert answer(service("What is 17 times 23? Reply with only the integer.")) == "391"
    prompts = [f"Repeat exactly this code and nothing else: FLARE{i}128" for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(service, prompts))
    for index, result in enumerate(results):
        assert answer(result) == f"FLARE{index}128"


def test_streamed_reasoning_and_answer(service):
    events = service("What is 17 times 23? Put only the integer in the final answer.",
                     reasoning_effort="low", stream=True, stream_options=dict(include_usage=True))
    choices = [choice for event in events for choice in event["choices"]]
    reasoning = "".join(choice.get("delta", {}).get("reasoning_content") or "" for choice in choices)
    content = "".join(choice.get("delta", {}).get("content") or "" for choice in choices)
    assert reasoning.strip()
    assert content.strip() == "391"
    assert choices[-1]["finish_reason"] == "stop"
    assert any(event.get("usage", {}).get("completion_tokens", 0) > 0
               for event in events if event.get("usage"))


def test_chunked_prefix_reuse_and_branching(service):
    chunk = service.chunk
    prefix = " ".join(f"Item {i} records code {i * 17 % 997}." for i in range(700 * chunk // 4096))
    history = [dict(role="user", content=prefix), dict(role="assistant", content="I have the item records.")]
    for index in (211, 677, 211):
        messages = history + [dict(role="user",
            content=f"What code does item {index} record? Reply with only the integer.")]
        first, second = service("", messages=messages), service("", messages=messages)
        assert first["usage"]["prompt_tokens"] > chunk
        assert second["usage"]["prompt_tokens_details"]["cached_tokens"] > chunk
        assert answer(first) == answer(second) == str(index * 17 % 997)


def test_tml_tool_call_and_result(service):
    tools = [dict(type="function", function=dict(name="lookup_weather", description="Get a city's weather.",
        parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"])))]
    prompt = "Use lookup_weather to get the weather in Paris."
    result = service(prompt, tools=tools, tool_choice="required")
    message = result["choices"][0]["message"]
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    call, = message["tool_calls"]
    assert call["function"]["name"] == "lookup_weather"
    assert json.loads(call["function"]["arguments"])["city"] == "Paris"
    result = service("", tools=tools, messages=[dict(role="user", content=prompt), message,
        dict(role="tool", tool_call_id=call["id"], content='{"temperature_c": 21, "condition": "sunny"}')])
    assert "21" in answer(result)


def test_strict_tml_tool_calls_and_truncation(service):
    url = os.environ["FLARE_INKLING2_TEST_URL"].rstrip("/")
    model_id = json.load(urllib.request.urlopen(url + "/v1/models", timeout=10))["data"][0]["id"]
    big = "123456789012345678901234567890"
    schema = dict(
        type="object",
        properties=dict(big_id=dict(type="integer"), city=dict(type="string", minLength=2)),
        required=["big_id", "city"],
        additionalProperties=False,
    )
    chat_tools = [dict(type="function", function=dict(
        name="record_city", description="Record an audit ID and city.", strict=True, parameters=schema))]
    prompt = f"Call record_city with big_id={big} and city='Paris'."

    # Chat Completions buffered: preserves 30-digit integer verbatim and property order.
    buffered = service(prompt, tools=chat_tools, tool_choice="required")
    call, = buffered["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "record_city"
    assert big in call["function"]["arguments"]
    parsed = json.loads(call["function"]["arguments"])
    assert list(parsed.keys()) == ["big_id", "city"] and parsed["city"] == "Paris"

    # Chat Completions streamed: buffers strict arguments into one validated delta.
    events = service(prompt, tools=chat_tools, tool_choice="required", stream=True)
    arg_chunks = [
        tc["function"]["arguments"]
        for event in events
        for choice in event.get("choices", [])
        for tc in choice.get("delta", {}).get("tool_calls") or []
        if tc.get("function", {}).get("arguments")
    ]
    assert len(arg_chunks) == 1 and big in arg_chunks[0], arg_chunks

    # Chat Completions max_tokens truncation omits unfinished strict calls cleanly.
    trunc_req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(dict(
            model=model_id,
            messages=[dict(role="user", content=prompt)],
            tools=chat_tools,
            tool_choice="auto",
            reasoning_effort="none",
            max_tokens=10,
            seed=1234,
        )).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(trunc_req, timeout=120) as resp:
        trunc = json.load(resp)
    assert trunc["choices"][0]["finish_reason"] == "length"
    assert not trunc["choices"][0]["message"].get("tool_calls")

    # Responses buffered + max_output_tokens truncation.
    resp_tools = [dict(type="function", name="record_city", description="Record an audit ID and city.",
                       strict=True, parameters=schema)]
    resp_req = urllib.request.Request(
        url + "/v1/responses",
        json.dumps(dict(
            model=model_id,
            input=prompt,
            tools=resp_tools,
            tool_choice="required",
            reasoning=dict(effort="none"),
            max_output_tokens=256,
        )).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(resp_req, timeout=120) as resp:
        resp_body = json.load(resp)
    assert resp_body["status"] == "completed"
    fcalls = [item for item in resp_body["output"] if item["type"] == "function_call"]
    assert len(fcalls) == 1 and big in fcalls[0]["arguments"]

    resp_trunc_req = urllib.request.Request(
        url + "/v1/responses",
        json.dumps(dict(
            model=model_id,
            input=prompt,
            tools=resp_tools,
            tool_choice="auto",
            reasoning=dict(effort="none"),
            max_output_tokens=10,
        )).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(resp_trunc_req, timeout=120) as resp:
        resp_trunc = json.load(resp)
    assert resp_trunc["status"] == "incomplete"
    assert not [item for item in resp_trunc["output"] if item["type"] == "function_call"]


def test_structured_response(service):
    schema = dict(type="object", properties=dict(result=dict(type="integer")), required=["result"],
                  additionalProperties=False)
    result = service("Return the product of 17 and 23 as result.",
        response_format=dict(type="json_schema", json_schema=dict(name="product", strict=True, schema=schema)))
    assert json.loads(answer(result)) == {"result": 391}


def test_images_across_a_prefill_chunk(service):
    content = [dict(type="text", text="filler " * (service.chunk + 4)),
        image("red", "FIRST 128"), image("blue", "SECOND 256"),
        dict(type="text", text="Read both image labels in their original order. Only output the labels.")]
    response = service(content)
    assert response["usage"]["prompt_tokens"] > service.chunk
    result = answer(response)
    assert "FIRST 128" in result and "SECOND 256" in result
    assert result.index("FIRST 128") < result.index("SECOND 256")


def test_four_images_and_four_concurrent_image_requests(service):
    labels = ("FIRST 128", "SECOND 256", "THIRD 512", "FOURTH 1024")
    pictures = [image(color, label) for color, label in
                zip(("red", "blue", "green", "orange"), labels, strict=True)]
    response = service([*pictures, dict(type="text", text="Read all four labels in order. Only output the labels.")])
    text = answer(response)
    assert all(label in text for label in labels), text
    assert [text.index(label) for label in labels] == sorted(text.index(label) for label in labels)
    prompts = [[picture, dict(type="text", text="Read the image label. Only output the label.")]
               for picture in pictures]
    with ThreadPoolExecutor(max_workers=4) as workers:
        responses = list(workers.map(service, prompts))
    for label, response in zip(labels, responses, strict=True):
        assert answer(response) == label
