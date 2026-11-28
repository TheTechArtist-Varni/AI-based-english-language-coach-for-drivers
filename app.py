import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "src"))

from database import (
    init_db,
    save_session,
    get_sessions,
    save_driver_feedback,
    get_driver_feedback
)


import sys
import io
import re
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "src"))

import streamlit as st
import pandas as pd
import plotly.express as px
from gtts import gTTS

from config import LANGUAGES
from pipeline import transcribe_audio, translate_to_english
from coach import (
    coach_message,
    create_practice_prompt,
    evaluate_practice
)
from database import init_db, save_session, get_sessions
from accent_vae import extract_speech_representation


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Driver English Coach",
    page_icon="🎧",
    layout="wide"
)

init_db()

st.title("🌐 Multilingual GenAI English Coach")

st.caption(
    "Speak in Hindi, Malayalam, Urdu or Arabic. "
    "Learn practical English, practise conversations "
    "and track your progress."
)


# --------------------------------------------------
# TEXT TO SPEECH
# --------------------------------------------------

def text_to_speech(text):

    if not text:
        return None

    try:
        audio_buffer = io.BytesIO()

        tts = gTTS(
            text=str(text),
            lang="en",
            slow=False
        )

        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)

        return audio_buffer

    except Exception as error:
        st.warning(f"Audio generation failed: {error}")
        return None


def display_text_and_speech(text, heading=None):

    if heading:
        st.markdown(f"### {heading}")

    st.write(text)

    audio = text_to_speech(text)

    if audio:
        st.audio(audio, format="audio/mp3")


# --------------------------------------------------
# EXTRACT PRACTICE SCORES
# --------------------------------------------------

def extract_scores(feedback):

    scores = {}

    score_names = {
        "grammar": "grammar",
        "clarity": "clarity",
        "politeness": "politeness",
        "relevance": "relevance"
    }

    for label, key in score_names.items():

        pattern = (
            rf"{label}\s*(?:\([^)]*\))?"
            rf"\s*[:\-]\s*([0-5](?:\.\d+)?)"
        )

        match = re.search(
            pattern,
            feedback,
            re.IGNORECASE
        )

        scores[key] = (
            float(match.group(1))
            if match else None
        )

    return scores


# --------------------------------------------------
# MAIN TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    " Voice Coach",
    " Practice",
    " My Progress",
    " Driver Feedback"
])

# ==================================================
# TAB 1: VOICE COACH
# ==================================================

with tab1:

    st.subheader("Speak in your preferred language")

    language = st.selectbox(
        "Select the language you are speaking",
        list(LANGUAGES.keys())
    )

    audio = st.audio_input("Record your message")

    if audio and st.button(
        "Understand and coach me",
        type="primary"
    ):

        audio_bytes = audio.getvalue()

        # WHISPER
        with st.spinner("Recognising your speech..."):

            transcript, detected = transcribe_audio(
                audio_bytes,
                "recording.wav",
                language=LANGUAGES[language]["whisper"]
            )

        if not transcript:

            st.warning("No speech was recognised.")

        else:

            st.markdown("### Recognised speech")
            st.write(transcript)

            st.caption(
                f"Selected language: {language} | "
                f"Whisper detected: {detected or 'Unknown'}"
            )

            # VAE
            st.markdown("---")

            with st.expander(
                "Experimental VAE speech representation"
            ):

                try:

                    with st.spinner(
                        "Extracting speech representation..."
                    ):

                        latent = extract_speech_representation(
                            audio_bytes
                        )

                    st.success(
                        "VAE successfully generated "
                        "a 16-dimensional speech representation."
                    )

                    latent_df = pd.DataFrame({
                        "Latent dimension": [
                            f"Dimension {i + 1}"
                            for i in range(len(latent))
                        ],
                        "Value": latent
                    })

                    st.dataframe(
                        latent_df,
                        use_container_width=True
                    )

                    st.caption(
                        "Experimental acoustic representation only. "
                        "It does not currently identify accents "
                        "or measure pronunciation accuracy."
                    )

                except Exception as error:

                    st.warning(
                        f"VAE analysis unavailable: {error}"
                    )

            # NLLB
            with st.spinner("Translating into English..."):

                english = translate_to_english(
                    transcript,
                    language
                )

            st.markdown("### 🇬🇧 English translation")

            display_text_and_speech(
                english,
                heading="Read and listen to the English meaning"
            )

            # OLLAMA
            with st.spinner(
                "Your AI English coach is preparing feedback..."
            ):

                feedback = coach_message(english)

            st.markdown("---")
            st.markdown("## 🎓 Your English coach")

            display_text_and_speech(
                feedback,
                heading="Your corrections and suggestions"
            )

            save_session(
                "voice_coaching",
                language,
                transcript,
                feedback
            )

            st.success("Voice coaching session saved!")


# ==================================================
# TAB 2: PRACTICE
# ==================================================

with tab2:

    st.subheader(
        "Practise real driver-passenger conversations"
    )

    scenario = st.selectbox(
        "Choose a scenario",
        [
            "Greeting a passenger",
            "Confirming the destination",
            "Asking a passenger to wait",
            "Explaining traffic or a delay",
            "Asking for clarification",
            "Handling a complaint politely"
        ]
    )

    level = st.selectbox(
        "Your English level",
        [
            "Beginner",
            "Elementary",
            "Intermediate"
        ]
    )

    if st.button("Start practice"):

        with st.spinner("Preparing your roleplay..."):

            opening = create_practice_prompt(
                scenario,
                level
            )

        st.session_state["practice_scenario"] = scenario
        st.session_state["practice_opening"] = opening

        st.session_state.pop("practice_feedback", None)

    if "practice_opening" in st.session_state:

        st.markdown("### Passenger conversation")

        display_text_and_speech(
            st.session_state["practice_opening"],
            heading="Read and listen to the passenger"
        )

        st.divider()

        answer = st.text_area(
            "Type your response in English",
            key="practice_answer"
        )

        if st.button("Get feedback"):

            if not answer.strip():

                st.warning(
                    "Please enter your response first."
                )

            else:

                with st.spinner("Evaluating your answer..."):

                    feedback = evaluate_practice(
                        st.session_state["practice_scenario"],
                        answer
                    )

                scores = extract_scores(feedback)

                st.session_state["practice_feedback"] = feedback

                save_session(
                    "practice",
                    st.session_state["practice_scenario"],
                    answer,
                    feedback,
                    grammar=scores["grammar"],
                    clarity=scores["clarity"],
                    politeness=scores["politeness"],
                    relevance=scores["relevance"]
                )

        if "practice_feedback" in st.session_state:

            st.markdown("### 🎓 Your feedback")

            display_text_and_speech(
                st.session_state["practice_feedback"],
                heading="Read and listen to your corrections"
            )


# ==================================================
# TAB 3: MY PROGRESS
# ==================================================

with tab3:

    st.subheader("Your learning history")

    rows = get_sessions()

    if not rows:

        st.info(
            "Complete a voice coaching or practice session "
            "to start building your progress history."
        )

    else:

        df = pd.DataFrame(
            rows,
            columns=[
                "Date",
                "Activity",
                "Scenario",
                "Your input",
                "Feedback",
                "Grammar",
                "Clarity",
                "Politeness",
                "Relevance"
            ]
        )

        st.metric(
            "Completed sessions",
            len(df)
        )

        st.dataframe(
            df[
                [
                    "Date",
                    "Activity",
                    "Scenario",
                    "Your input"
                ]
            ],
            use_container_width=True
        )

        score_cols = [
            "Grammar",
            "Clarity",
            "Politeness",
            "Relevance"
        ]

        scored = df.dropna(
            subset=score_cols,
            how="all"
        )

        if not scored.empty:

            long_df = scored.melt(
                id_vars=["Date"],
                value_vars=score_cols,
                var_name="Skill",
                value_name="Score"
            ).dropna()

            if not long_df.empty:

                fig = px.line(
                    long_df,
                    x="Date",
                    y="Score",
                    color="Skill",
                    title="Practice skill scores over time",
                    markers=True
                )

                fig.update_yaxes(
                    range=[0, 5]
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        with st.expander("View previous AI feedback"):

            for _, row in df.iterrows():

                st.markdown(
                    f"**{row['Date']} — {row['Activity']}**"
                )

                st.write(row["Feedback"])

                st.divider()


# ==================================================
# TAB 4: DRIVER FEEDBACK
# ==================================================

with tab4:

    st.subheader("We value your feedback!")

    st.write(
        "Help us improve the English learning experience "
        "for professional drivers."
    )

    with st.form("driver_feedback_form"):

        rating = st.select_slider(
            "How would you rate your overall experience?",
            options=[1, 2, 3, 4, 5],
            value=4,
            format_func=lambda x: "⭐" * x
        )

        ease = st.selectbox(
            "Was the application easy to use?",
            [
                "Very easy",
                "Easy",
                "Neutral",
                "Difficult",
                "Very difficult"
            ]
        )

        helpfulness = st.radio(
            "Did the English corrections and suggestions help you?",
            [
                "Yes, very helpful",
                "Somewhat helpful",
                "Not very helpful",
                "Not helpful"
            ]
        )

        comments = st.text_area(
            "What did you like? What should we improve?",
            placeholder="Share your suggestions or report a problem..."
        )

        submitted = st.form_submit_button(
            "Submit feedback",
            type="primary"
        )

        if submitted:

            save_driver_feedback(
                rating,
                ease,
                helpfulness,
                comments
            )

            st.success(
                "Thank you! Your feedback has been submitted."
            )

    st.divider()

    st.subheader("Previous driver feedback")

    feedback_rows = get_driver_feedback()

    if feedback_rows:

        feedback_df = pd.DataFrame(
            feedback_rows,
            columns=[
                "Date",
                "Rating",
                "Ease of use",
                "Helpfulness",
                "Comments"
            ]
        )

        st.dataframe(
            feedback_df,
            use_container_width=True
        )

        average_rating = feedback_df["Rating"].mean()

        st.metric(
            "Average driver rating",
            f"{average_rating:.1f}/5 ⭐"
        )

    else:

        st.info("No feedback submitted yet.")
