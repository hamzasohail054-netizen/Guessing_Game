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

MODEL_DEFAULT = "llama-3.3-70b-versatile"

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
    st.session_state.game_history.append(
        {"role": "assistant", "content": json.dumps(result)}
    )
    return result


def start_new_game() -> None:
    st.session_state.game_history = []
    st.session_state.current_result = None
    st.session_state.game_started = True
    st.session_state.game_over = False
    st.session_state.turn_count = 0


if "game_started" not in st.session_state:
    st.session_state.game_started = False
if "game_history" not in st.session_state:
    st.session_state.game_history = []
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "game_over" not in st.session_state:
    st.session_state.game_over = False
if "turn_count" not in st.session_state:
    st.session_state.turn_count = 0
if "model_name" not in st.session_state:
    st.session_state.model_name = MODEL_DEFAULT

st.title("🧠 Mind Reader")
st.subheader("Think of a famous person. I'll try to guess who it is.")
st.write("Choose anyone well-known — an actor, athlete, musician, historical figure, scientist, politician, or someone else. Keep the person in your mind; don't type their name.")

with st.sidebar:
    st.header("Game settings")
    api_key_input = st.text_input(
        "Groq API key",
        type="password",
        value="",
        help="Your key is used only for Groq API requests during this session.",
    )
    if api_key_input:
        st.session_state.groq_api_key = api_key_input

    st.session_state.model_name = st.text_input(
        "Groq model",
        value=st.session_state.model_name,
        help="For example: llama-3.3-70b-versatile. Use a model available to your Groq account.",
    )
    st.caption("You can also set GROQ_API_KEY in a .env file.")

if not st.session_state.game_started:
    st.info("Think of a famous person, then press **Start game** when you're ready.")
    if st.button("Start game", type="primary", use_container_width=True):
        try:
            start_new_game()
            with st.spinner("Thinking of the best first question..."):
                st.session_state.current_result = ask_game_engine(
                    "The player has chosen a famous person. Start the game with your first broad question."
                )
            st.rerun()
        except Exception as exc:
            st.error(f"Could not start the game: {exc}")

else:
    st.markdown(f"**Question {st.session_state.turn_count + 1}**")

    result = st.session_state.current_result
    if result:
        st.markdown("### " + result["message"])

        if result["type"] == "win":
            st.success("I got it! 🎉")
            st.session_state.game_over = True

        elif result["type"] == "guess":
            st.write("Am I right?")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Yes, that's right! 🎉", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Celebrating..."):
                            st.session_state.current_result = ask_game_engine(
                                "Yes, that is the correct person. Confirm the win briefly."
                            )
                        st.session_state.game_over = True
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Something went wrong: {exc}")
            with col2:
                if st.button("No, try again", use_container_width=True):
                    try:
                        with st.spinner("Reconsidering..."):
                            st.session_state.current_result = ask_game_engine(
                                "No, that guess is incorrect. Do not repeat it. Ask another useful question."
                            )
                        st.session_state.turn_count += 1
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Something went wrong: {exc}")

        elif result["type"] == "question":
            st.write("Choose the answer that fits best:")
            col1, col2, col3 = st.columns(3)
            answer = None
            with col1:
                if st.button("Yes", use_container_width=True):
                    answer = "Yes"
            with col2:
                if st.button("No", use_container_width=True):
                    answer = "No"
            with col3:
                if st.button("Not sure", use_container_width=True):
                    answer = "Not sure"

            if answer:
                try:
                    with st.spinner("Narrowing it down..."):
                        st.session_state.current_result = ask_game_engine(answer)
                    st.session_state.turn_count += 1
                    st.rerun()
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")

    if st.session_state.game_over:
        st.balloons()
        if st.button("Play again", type="primary", use_container_width=True):
            start_new_game()
            st.rerun()

    if not st.session_state.game_over:
        st.divider()
        if st.button("Restart game", use_container_width=True):
            start_new_game()
            st.rerun()

st.caption("Powered by Groq • A small AI guessing game")
