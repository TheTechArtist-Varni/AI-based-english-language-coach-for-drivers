import ollama
from config import OLLAMA_MODEL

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

def coach_message(english_meaning: str):
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Help me express this in professional English: {english_meaning}"}
        ],
        options={"temperature": 0.3}
    )
    return response["message"]["content"]

def create_practice_prompt(scenario: str, level: str):
    prompt = f"""
Create a short roleplay for a driver learning English.
Scenario: {scenario}
Learner level: {level}
Act as the passenger. Ask one question at a time and wait for the learner.
Use realistic, polite language. Do not provide the learner's answer in advance.
"""
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.6}
    )
    return response["message"]["content"]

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
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2}
    )
    return response["message"]["content"]
