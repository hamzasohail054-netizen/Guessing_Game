"""Guess the Famous Person: a 20-questions style game powered by Groq."""

import json
import os

import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError

load_dotenv()

MODEL = "openai/gpt-oss-120b"
MAX_QUESTIONS = 25
ANSWERS = ["Yes", "No", "Probably", "Probably not", "Don't know"]

SYSTEM_PROMPT = """You are playing a guessing game. The user is thinking of a famous
person (real, living or dead) and you must work out who it is.

Rules:
- Ask exactly one question at a time, answerable with: Yes, No, Probably,
  Probably not, or Don't know.
- Start broad (real, alive, gender, field, region, era) and then narrow down.
  Each question should split the remaining candidates as evenly as possible.
- Never repeat a question and never contradict earlier answers.
- Users can make mistakes, so tolerate one odd answer.
- Do not assume the person is Western; consider people from all countries.
- Make a guess only when you are quite confident. Never guess a rejected name again.

Reply with ONLY a JSON object in one of these forms:
{"type": "question", "text": "Is this person alive?"}
{"type": "guess", "name": "Full Name"}
"""


def get_next_move(client, history):
    """Ask the model for the next question or guess, based on the game so far."""
    asked = sum(1 for turn in history if turn["type"] == "question")
    transcript = "\n".join(
        f"Q: {t['text']} A: {t['answer']}"
        if t["type"] == "question"
        else f"Guess: {t['text']} -> WRONG"
        for t in history
    ) or "No questions asked yet."

    instruction = f"Game so far:\n{transcript}\n\nQuestions used: {asked}/{MAX_QUESTIONS}."
    must_guess = asked >= MAX_QUESTIONS
    if must_guess:
        instruction += " No questions left. You MUST reply with a guess now."

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        response_format={"type": "json_object"},
        temperature=0.4,
        max_completion_tokens=2048,
    )
    data = json.loads(response.choices[0].message.content or "")

    kind = data.get("type") if isinstance(data, dict) else None
    text = data.get("name" if kind == "guess" else "text") if kind in ("question", "guess") else None
    if not isinstance(text, str) or not text.strip() or (must_guess and kind != "guess"):
        raise ValueError("The model returned an unexpected reply.")
    return {"type": kind, "text": text.strip()}


def reset_game(status="start"):
    st.session_state.status = status  # start | playing | won | lost
    st.session_state.history = []
    st.session_state.move = None


def answer_question(answer):
    move = st.session_state.move
    if move is None:  # ignore double clicks
        return
    st.session_state.history.append({**move, "answer": answer})
    st.session_state.move = None


def judge_guess(correct):
    move = st.session_state.move
    if move is None:
        return
    if correct:
        st.session_state.status = "won"
        return
    history = st.session_state.history
    history.append({**move, "answer": "No"})
    st.session_state.move = None
    asked = sum(1 for t in history if t["type"] == "question")
    wrong_guesses = sum(1 for t in history if t["type"] == "guess")
    # After the questions run out, allow 3 wrong guesses in total, then give up.
    if asked >= MAX_QUESTIONS and wrong_guesses >= 3:
        st.session_state.status = "lost"


st.set_page_config(page_title="Guess the Famous Person", page_icon="🔮")
st.title("🔮 Guess the Famous Person")

if "status" not in st.session_state:
    reset_game()

with st.sidebar:
    api_key = os.getenv("GROQ_API_KEY") or st.text_input("Groq API key", type="password")
    st.button("Restart game", on_click=reset_game)

status = st.session_state.status
history = st.session_state.history

if status == "start":
    st.subheader("Think of any famous person in your mind.")
    st.write("I will ask you questions until I guess who it is.")
    st.button("I'm ready", type="primary", on_click=reset_game, args=("playing",))

elif status == "playing":
    if not api_key:
        st.info("Add your Groq API key in the sidebar to start.")
        st.stop()

    if st.session_state.move is None:
        try:
            with st.spinner("Thinking..."):
                st.session_state.move = get_next_move(Groq(api_key=api_key), history)
        except (GroqError, ValueError) as error:
            st.error(f"Could not get the next question: {error}")
            st.button("Try again")
            st.stop()

    move = st.session_state.move
    turn = len(history)  # makes button keys unique for every turn
    number = sum(1 for t in history if t["type"] == "question") + 1

    if move["type"] == "question":
        st.caption(f"Question {number} of {MAX_QUESTIONS}")
        st.subheader(move["text"])
        for column, option in zip(st.columns(len(ANSWERS)), ANSWERS):
            column.button(option, key=f"{turn}-{option}", on_click=answer_question,
                          args=(option,), width="stretch")
    else:
        st.subheader(f"Is it **{move['text']}**?")
        yes, no = st.columns(2)
        yes.button("Yes, correct!", key=f"{turn}-yes", type="primary",
                   on_click=judge_guess, args=(True,), width="stretch")
        no.button("No, keep trying", key=f"{turn}-no",
                  on_click=judge_guess, args=(False,), width="stretch")

elif status == "won":
    st.success(f"I got it! You were thinking of **{st.session_state.move['text']}**.")
    st.balloons()
    st.button("Play again", on_click=reset_game, args=("playing",))

else:
    st.warning("You win! I could not guess your person.")
    st.button("Play again", on_click=reset_game, args=("playing",))

if history:
    with st.expander("Your answers so far"):
        for item in history:
            label = item["text"] if item["type"] == "question" else f"Guess: {item['text']}"
            st.write(f"{label} → {item['answer']}")
