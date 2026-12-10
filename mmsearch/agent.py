"""The agent loop: send the conversation, run the tools Claude asks for, send the results back, repeat."""
import anthropic

MODEL = "claude-sonnet-5-5"
# Claude Sonnet 5.5's prices, in dollars per million tokens.
PRICE_IN, PRICE_OUT = 2.00, 10.00


def run(question: str, system: str, tools: list[dict], handlers: dict, client=None, on_step=print):
    """Answer a question with tools.

    tools:    the tool definitions sent to Claude (name, description, input_schema).
    handlers: for each tool name, the Python function that runs it. It returns the tool_result content.
    Returns the answer text, the whole conversation, and the tokens used.
    """
    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    messages = [{"role": "user", "content": question}]
    used = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "tool_calls": 0}

    for step in range(1, 11):  # a safety limit of 10 model calls
        reply = client.messages.create(
            model=MODEL, max_tokens=4096, system=system, tools=tools, messages=messages
        )
        used["model_calls"] += 1
        used["input_tokens"] += reply.usage.input_tokens
        used["output_tokens"] += reply.usage.output_tokens
        # The reply goes back whole on the next call (its thinking blocks included).
        messages.append({"role": "assistant", "content": reply.content})

        calls = [block for block in reply.content if block.type == "tool_use"]
        if not calls:  # no tool call: this reply is the answer
            answer = "".join(block.text for block in reply.content if block.type == "text")
            return answer, messages, used

        results = []
        for call in calls:
            on_step(f"step {step}: {call.name}({_args(call.input)})")
            used["tool_calls"] += 1
            results.append({
                "type": "tool_result",
                "tool_use_id": call.id,  # matches this result to its call
                "content": handlers[call.name](**call.input),
            })
        messages.append({"role": "user", "content": results})

    raise RuntimeError("no answer after 10 model calls")


def cost(used: dict) -> float:
    """Dollars spent, from the tokens used."""
    return (used["input_tokens"] * PRICE_IN + used["output_tokens"] * PRICE_OUT) / 1_000_000


def calls(used: dict) -> str:
    """'2 model calls, 1 tool call'"""
    m, t = used["model_calls"], used["tool_calls"]
    return f"{m} model call{'s' * (m != 1)}, {t} tool call{'s' * (t != 1)}"


def _args(tool_input: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in tool_input.items())
