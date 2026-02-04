from pathlib import Path

from langchain.messages import AIMessage, AIMessageChunk, AnyMessage, ToolMessage, HumanMessage
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain_ollama import ChatOllama
from langchain_community.agent_toolkits import FileManagementToolkit
from langchain.agents import create_agent
from helper.tools import read_test_logs, read_data
import time

# for now set it statically
BASE_DIR = Path(__file__).parent.parent.parent
DATA_PATH = BASE_DIR / 'data' / 'NEW2_selector_listbox.json'

MAX_LENGTH_OF_CONTENT = 5

_is_printing_text = False
_last_was_dot = False

@dynamic_prompt
def state_aware_prompt(request: ModelRequest) -> str:
    n = len(request.messages)

    # should probably modify this to become modes
    prompt = (
        "\nTool rules:\n"
        "- If asked to read/summarize test logs, call read_test_logs() immediately and do not ask for a file path.\n"
        "- Do NOT ask the user for a file path.\n"
        "- File path is provided in the tool itself\n"
        "- Tell the user if there is anything wrong with the path provided\n"
    )

    if n > 10:
        prompt += "\nConversation is long: be concise and avoid repeating."

    return prompt

BASE_DIR = Path(__file__).parent
ROOT_DIR = BASE_DIR.parent.parent
TEST_LOG_PATH = ROOT_DIR / "ui_automation" / "test_case" / "log_dir" / "log_file.json"

toolkit = FileManagementToolkit(
    root_dir=str(ROOT_DIR / "ui_automation" / "test_case" / "log_dir"),
    selected_tools=["read_file", "list_directory"]
)


llm = ChatOllama(model= "qwen3:0.6b")

agent = create_agent(
    model= llm,
    tools= [read_test_logs, read_data],
    middleware= [state_aware_prompt]
)

# make the main loop for conversation with LocalLLM 

def _render_message_chunk(chunk: AIMessageChunk) -> None:
    global _is_printing_text, _last_was_dot

    # Get streamed text (some setups use .content, so we fallback too)
    text = getattr(chunk, "text", None)

    if not text:
        c = getattr(chunk, "content", None)
        if isinstance(c, str):
            text = c
        elif isinstance(c, list) and c:
            text = "".join(str(x) for x in c)

    if text:
        print(text, end="", flush=True)
    # If we have real text, stop heartbeat dots and print normally
    if text:
        if not _is_printing_text:
            # first time we see text, move to a clean new line if we were dotting
            if _last_was_dot:
                print("\n", end="", flush=True)
            _is_printing_text = True

        print(text, end="", flush=True)
        _last_was_dot = False
        return

    # No text in this chunk -> heartbeat dot (only until text starts)
    if not _is_printing_text:
        print(".", end="", flush=True)
        _last_was_dot = True

    # Tool call chunks can appear even without normal text
    tool_chunks = getattr(chunk, "tool_call_chunks", None)
    if tool_chunks:
        if _last_was_dot:
            print("\n", end="", flush=True)
            _last_was_dot = False
        print("[tool_call_chunks]", tool_chunks, flush=True)


def _render_completed_message(message: AnyMessage) -> None:
    # Completed tool calls (after the model decided the full call)
    if isinstance(message, AIMessage) and message.tool_calls:
        print("\n[tool_calls]", message.tool_calls, flush=True)

    # Tool results
    if isinstance(message, ToolMessage):
        print("\n[tool_result]", message.content, flush=True)


def main():
    print("LocalLLM chat started. Type /exit or /quit to stop.\n")

# should lessen the message list
    messages: list[AnyMessage] = []

    if len(messages) > MAX_LENGTH_OF_CONTENT:
        messages = messages[-MAX_LENGTH_OF_CONTENT]
    while True:
        user_text = input("you> ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit"}:
            print("bye.")
            break

        messages.append(HumanMessage(content=user_text))

        latest_messages_state = None  # will capture updated full history from agent

        for stream_mode, data in agent.stream(
            {"messages": messages},
            stream_mode=["messages", "updates"],
        ):
            if stream_mode == "messages":
                token, metadata = data
                if isinstance(token, AIMessageChunk):
                    _render_message_chunk(token)

            elif stream_mode == "updates":
                # data is typically a dict like {"model": {...}, "tools": {...}}
                for source, update in data.items():
                    if not isinstance(update, dict):
                        continue
                    if "messages" in update and update["messages"]:
                        latest_messages_state = update["messages"]
                        last_msg = update["messages"][-1]
                        _render_completed_message(last_msg)

        print("\n", flush=True)

        # IMPORTANT: keep the full updated history (includes AI + tool messages)
        if latest_messages_state is not None:
            messages = latest_messages_state

        # IMPORTANT: keep the final assistant message in history
        # The agent stream usually appends model messages in updates; we’ll try to grab it safely.
        # If your agent already mutates internal state, this is harmless; if not, this preserves chat memory.
        # Find the last AIMessage emitted in updates (best effort):
        # (If your framework already returns/updates state elsewhere, you can remove this part.)
        #
        # Simple heuristic: if the last message in the stream wasn't added, your next turn will feel stateless.
        # If you notice "stateless" behavior, tell me what agent.stream returns in updates and I’ll tune this.


if __name__ == "__main__":
    main()



