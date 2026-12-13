
import streamlit as st
import os

from workflow import StudyPackWorkflow, WorkflowError


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Study Pack Generator",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# SESSION STATE
# ==========================================

if "results" not in st.session_state:
    st.session_state.results = None

if "user_data" not in st.session_state:
    st.session_state.user_data = None


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("📚 AI Study Pack Generator")

st.markdown(
    """
    ### Your Personal AI Learning Assistant

    Generate a complete personalized study pack using
    a multi-stage AI workflow.

    Our five AI agents will plan, generate content,
    create assessments, review quality, and refine
    your final study material.
    """
)

st.divider()


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

with st.sidebar:

    st.header("⚙️ Application Settings")

    st.markdown("### Groq API Configuration")

    api_key = st.text_input(
        "Enter your Groq API Key",
        type="password",
        help="Get your API key from console.groq.com"
    )

    model = st.selectbox(
        "Select AI Model",
        [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b"
        ],
        index=0
    )

    st.divider()

    st.markdown("### AI Workflow")

    workflow_stages = [
        "1. Planning Agent",
        "2. Content Generation Agent",
        "3. Assessment Agent",
        "4. Review Agent",
        "5. Refinement Agent"
    ]

    for stage in workflow_stages:
        st.write("✓ " + stage)

    st.divider()

    st.caption(
        "Powered by Streamlit, Python, and Groq API."
    )


# ==========================================
# USER INPUT SECTION
# ==========================================

st.header("🎯 Create Your Personalized Study Pack")

st.write(
    "Tell us about your learning requirements. "
    "Our AI agents will use this information to "
    "create your personalized study material."
)

with st.form("study_pack_form"):

    col1, col2 = st.columns(2)

    with col1:

        topic = st.text_input(
            "What do you want to learn?",
            placeholder="e.g. Python Programming"
        )

        level = st.selectbox(
            "Your Current Knowledge Level",
            [
                "Beginner",
                "Intermediate",
                "Advanced"
            ]
        )

        duration = st.selectbox(
            "How much time do you have?",
            [
                "1 Week",
                "2 Weeks",
                "1 Month",
                "2 Months",
                "3 Months",
                "6 Months"
            ]
        )

    with col2:

        hours = st.selectbox(
            "Daily Study Hours",
            [
                "1 Hour",
                "2 Hours",
                "3 Hours",
                "4 Hours",
                "5+ Hours"
            ]
        )

        style = st.selectbox(
            "Preferred Learning Style",
            [
                "Simple explanations and examples",
                "Practical learning and exercises",
                "Theory and conceptual understanding",
                "A combination of all"
            ]
        )

    goals = st.text_area(
        "What do you want to achieve?",
        placeholder=(
            "e.g. I want to learn Python from scratch "
            "and develop basic projects."
        ),
        height=100
    )

    submitted = st.form_submit_button(
        "🚀 Generate My Study Pack",
        use_container_width=True
    )


# ==========================================
# WORKFLOW EXECUTION
# ==========================================

if submitted:

    if not api_key.strip():
        st.error("Please enter your Groq API key.")

    elif not topic.strip():
        st.error("Please enter a learning topic.")

    elif not goals.strip():
        st.error("Please describe your learning goals.")

    else:

        user_data = {
            "topic": topic.strip(),
            "level": level,
            "duration": duration,
            "hours": hours,
            "style": style,
            "goals": goals.strip()
        }

        st.session_state.results = None
        st.session_state.user_data = user_data

        try:

            workflow = StudyPackWorkflow(
                api_key=api_key.strip(),
                model=model
            )

            st.divider()

            st.header("🤖 AI Workflow Execution")

            progress_bar = st.progress(0)

            status_text = st.empty()

            stage_names = [
                "Planning Agent",
                "Content Generation Agent",
                "Assessment Agent",
                "Review Agent",
                "Refinement Agent"
            ]

            current_stage = {"index": 0}

            def update_progress(stage):

                current_stage["index"] += 1

                progress = current_stage["index"] / 5

                progress_bar.progress(progress)

                status_text.info(
                    f"⚙️ Running {stage} "
                    f"({current_stage['index']}/5)"
                )

            with st.spinner(
                "AI agents are working on your study pack..."
            ):

                results = workflow.generate_study_pack(
                    user_data,
                    progress_callback=update_progress
                )

            progress_bar.progress(1.0)

            status_text.success(
                "🎉 All five AI stages completed successfully!"
            )

            st.session_state.results = results

            st.balloons()

        except WorkflowError as e:

            st.error(f"Workflow Error: {str(e)}")

            st.info(
                "You can try again. Check your API key, "
                "internet connection, and Groq usage limits."
            )

        except Exception as e:

            st.error(
                f"Unexpected application error: {str(e)}"
            )


# ==========================================
# DISPLAY GENERATED RESULTS
# ==========================================

if st.session_state.results:

    results = st.session_state.results

    st.divider()

    st.header("📖 Your Generated Study Pack")

    st.success(
        f"Study pack successfully generated for: "
        f"{st.session_state.user_data['topic']}"
    )

    # Individual agent outputs

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📋 Learning Plan",
            "📚 Study Content",
            "📝 Assessment",
            "🔍 Review",
            "✨ Final Study Pack",
            "📊 Student Profile"
        ]
    )

    with tab1:

        st.subheader("Stage 1: Planning Agent")

        st.markdown(results["plan"])

    with tab2:

        st.subheader("Stage 2: Content Generation Agent")

        st.markdown(results["content"])

    with tab3:

        st.subheader("Stage 3: Assessment Agent")

        st.markdown(results["assessment"])

    with tab4:

        st.subheader("Stage 4: Review Agent")

        st.markdown(results["review"])

    with tab5:

        st.subheader("Stage 5: Refinement Agent")

        st.markdown(results["final_pack"])

        st.download_button(
            label="⬇️ Download Final Study Pack",
            data=results["final_pack"],
            file_name="personalized_study_pack.md",
            mime="text/markdown",
            use_container_width=True
        )

    with tab6:

        st.subheader("Your Learning Profile")

        profile = st.session_state.user_data

        for key, value in profile.items():

            st.markdown(
                f"**{key.replace('_', ' ').title()}:** {value}"
            )

    st.divider()

    if st.button(
        "🔄 Create Another Study Pack",
        use_container_width=True
    ):

        st.session_state.results = None
        st.session_state.user_data = None

        st.rerun()


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        AI Study Pack Generator | Multi-Agent AI Workflow
        <br>
        Built with Python, Streamlit and Groq API
    </div>
    """,
    unsafe_allow_html=True
)
