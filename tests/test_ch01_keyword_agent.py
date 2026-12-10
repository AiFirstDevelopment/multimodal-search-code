from types import SimpleNamespace

from mmsearch import agent, keyword
from mmsearch.text_tools import make_search


def test_words_drop_stop_words_and_case():
    assert keyword.words("What is the RATE of pulses?") == ["rate", "pulses"]


def test_search_ranks_by_word_count():
    docs = {"a": "relay relay valve", "b": "relay", "c": "tank"}
    assert keyword.search(docs, "relay") == [("a", 2), ("b", 1)]


def test_search_tool_formats_pages():
    tool = make_search({"196": "pulse mode text"})
    assert tool("pulse") == "[p196]\npulse mode text"
    assert tool("nothing") == "No pages matched."


class ScriptedClient:
    """Stands in for anthropic.Anthropic: returns the replies it was given, in order."""
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **request):
        self.requests.append(request)
        return self.replies.pop(0)


def reply(*blocks):
    return SimpleNamespace(content=list(blocks), usage=SimpleNamespace(input_tokens=100, output_tokens=10))


def test_loop_runs_tool_then_answers():
    client = ScriptedClient([
        reply(SimpleNamespace(type="tool_use", id="t1", name="search", input={"query": "pulse"})),
        reply(SimpleNamespace(type="text", text="Five per second [p196].")),
    ])
    answer, messages, used = agent.run(
        "q", "sys", [], {"search": lambda query: f"result for {query}"}, client=client, on_step=lambda s: None
    )
    assert answer == "Five per second [p196]."
    assert used["model_calls"] == 2 and used["tool_calls"] == 1
    # The conversation: question, tool call, tool_result (matched to its call by id), answer.
    result = messages[2]["content"][0]
    assert result == {"type": "tool_result", "tool_use_id": "t1", "content": "result for pulse"}


def test_cost():
    assert agent.cost({"input_tokens": 1_000_000, "output_tokens": 100_000}) == 3.0
