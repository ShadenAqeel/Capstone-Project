"""One real call through the client: the key, the model name and structured output work. Costs well under 0.01 USD.

Marked slow, so the quick check never calls the API. After the first run the answer is served from nlp/cache/llm/.
"""
import pytest

from nlp.llm import client as C

SCHEMA = {"type": "object",
          "properties": {"sentence": {"type": "string"}, "states_a_percentage": {"type": "boolean"}},
          "required": ["sentence", "states_a_percentage"], "additionalProperties": False}


@pytest.mark.slow
def test_one_live_call_returns_valid_json():
    request = C.make_request(
        system="Copy the sentence exactly as written and say whether it states a percentage. Answer in the JSON format.",
        user="بلغت نسبة الصرف 45% من قيمة القرض.",                  # synthetic sentence
        json_schema=SCHEMA)
    client = C.get_client()
    answer = client.complete(request)
    value = C.parse_json(answer)
    assert set(value) == {"sentence", "states_a_percentage"}
    assert value["states_a_percentage"] is True
    print(f"\ncached={answer.cached} input_tokens={answer.input_tokens} output_tokens={answer.output_tokens} "
          f"cost_usd={answer.cost_usd} answer={answer.text}")
