import os
from groq import Groq
import streamlit as st

SYSTEM_PROMPT = """
You are a kind, practical English communication coach for professional drivers.
The learner may be a beginner. Use simple English and never shame the learner.

When given a message, return:
1. Natural, polite English sentence.
2. A short explanation of important grammar/vocabulary changes.
3. One alternative sentence a driver could use with a passenger.
4. One short practice question.

Do not invent details that were not in the learner's message.
Keep the answer concise.
"""


def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Please configure it in Streamlit Secrets.")

    return Groq(api_key=api_key)


def generate_response(messages, temperature=0.3):
    client = get_groq_client()

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=temperature,
        max_completion_tokens=500
    )

    return response.choices[0].message.content


def coach_message(english_meaning: str):
    return generate_response(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Help me express this in professional English: {english_meaning}"
            }
        ],
        temperature=0.3
    )


def create_practice_prompt(scenario: str, level: str):
    prompt = f"""
Create a short roleplay for a driver learning English.

Scenario: {scenario}
Learner level: {level}

Act as the passenger. Ask one question at a time and wait for the learner.
Use realistic, polite language. Do not provide the learner's answer in advance.
"""

    return generate_response(
        [{"role": "user", "content": prompt}],
        temperature=0.6
    )


def evaluate_practice(scenario: str, learner_answer: str):
    prompt = f"""
Evaluate this English practice answer from a driver.

Scenario: {scenario}
Learner answer: {learner_answer}

Give feedback in these categories:
- Grammar (0-5)
- Clarity (0-5)
- Politeness (0-5)
- Relevance to the scenario (0-5)

Then give one corrected answer and one specific thing to practise next.

Be encouraging. Scores are coaching estimates, not a formal language certification.
"""

    return generate_response(
        [{"role": "user", "content": prompt}],
        temperature=0.2
    )
