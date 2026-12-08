import json
import os
from typing import Any, Dict

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="Mind Reader",
    page_icon="🧠",
    layout="centered",
)

MODEL_DEFAULT = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """
You are the engine behind a fun 'guess the famous person' game.
The player has silently chosen one famous person. Your job is to identify that
person by asking concise, useful questions, then making a guess.

Rules:
- Ask exactly ONE question per turn.
- Prefer questions answerable with Yes, No, or Not sure. You may occasionally
  offer a short set of choices if that is substantially more useful.
- Start broad (for example: alive, known mainly for entertainment, politics,
  sports, music, science, etc.), then narrow down systematically.
- Do not assume facts that the player has not confirmed.
- Keep track of all answers in the conversation.
- After enough evidence, make a single best guess. Do not guess too early.
- If the player says the guess is wrong, acknowledge it and continue asking.
- If the player says they do not know, treat it as unknown rather than No.
- Never claim certainty. Be playful and friendly, but keep questions clear.
- Do not ask the player to reveal the person's name before the final guess.

You MUST respond with valid JSON only, using this exact shape:
{
  "type": "question" or "guess" or "win",
  "message": "The question or guess to show the player",
  "guess": "A person's name, only when type is guess or win",
  "reason": "A brief explanation, optional"
}

Use type="question" when asking for more information.
Use type="guess" when proposing a person and waiting for the player's confirmation.
Use type="win" only after the player confirms your guess is correct.
"""

def get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY") or st.session_state.get("groq_api_key")
    if not api_key:
        raise ValueError("Please add your Groq API key in the sidebar or set GROQ_API_KEY.")
    return Groq(api_key=api_key)


def parse_json_response(content: str) -> Dict[str, Any]:
    """Parse model JSON, tolerating accidental Markdown code fences."""
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    data = json.loads(cleaned)
    if data.get("type") not in {"question", "guess", "win"}:
        raise ValueError("The model returned an unsupported response type.")
    if not isinstance(data.get("message"), str):
        raise ValueError("The model response did not include a message.")
    return data


def ask_game_engine(user_message: str | None = None) -> Dict[str, Any]:
    client = get_client()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(st.session_state.game_history)

    if user_message is not None:
        messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=st.session_state.model_name,
        messages=messages,
        temperature=0.55,
        max_tokens=250,
        response_format={"type": "json_object"},
    )
    result = parse_json_response(response.choices[0].message.content)

    # Keep the complete exchange so the model can reason over prior answers.
    if user_message is not None:
        st.session_state.game_history.append(
            {"role": "user", "content": user_message}
        )
    st.session_state.game_history.append({"role": "assistant", "content": json.dumps(result)})
    return result
