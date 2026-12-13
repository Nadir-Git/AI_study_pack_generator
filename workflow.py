
import json
from groq import Groq, RateLimitError, APIConnectionError, APIStatusError


# =====================================================
# CUSTOM WORKFLOW ERROR
# =====================================================

class WorkflowError(Exception):
    """Custom exception for AI workflow errors."""
    pass


# =====================================================
# MAIN WORKFLOW CLASS
# =====================================================

class StudyPackWorkflow:

    def __init__(self, api_key, model="openai/gpt-oss-20b"):

        if not api_key:
            raise WorkflowError("Groq API key is missing.")

        self.client = Groq(api_key=api_key)
        self.model = model

    # =================================================
    # CONTEXT MANAGEMENT
    # =================================================

    def limit_context(self, text, max_chars=6000):
        """Limit text size before passing it to another AI agent."""

        if not text:
            return ""

        text = str(text)

        if len(text) <= max_chars:
            return text

        return (
            text[:max_chars]
            + "\n\n[Content shortened to fit the AI request limit.]"
        )

    # =================================================
    # COMMON AI FUNCTION
    # =================================================

    def call_ai(self, stage, prompt, temperature=0.4):

        try:

            response = self.client.chat.completions.create(

                model=self.model,

                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert educational AI assistant. "
                            "Create accurate, structured, practical, and "
                            "student-friendly learning material. "
                            "Follow the requested task carefully."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                temperature=temperature,

                max_completion_tokens=4000
            )

            result = response.choices[0].message.content

            if not result or not result.strip():

                raise WorkflowError(
                    f"{stage} returned an empty response."
                )

            return result.strip()

        except WorkflowError:
            raise

        except RateLimitError as e:

            raise WorkflowError(
                f"{stage}: Groq rate limit reached. "
                "Please wait and try again."
            ) from e

        except APIConnectionError as e:

            raise WorkflowError(
                f"{stage}: Unable to connect to Groq. "
                "Check your internet connection."
            ) from e

        except APIStatusError as e:

            if e.status_code == 413:

                raise WorkflowError(
                    f"{stage}: Groq rejected the request because "
                    "it was too large (HTTP 413). "
                    "Try a shorter topic or smaller study material."
                ) from e

            raise WorkflowError(
                f"{stage}: Groq API error "
                f"({e.status_code}). Check your API configuration."
            ) from e

        except Exception as e:

            raise WorkflowError(
                f"{stage} failed: {str(e)}"
            ) from e

    # =================================================
    # STAGE 1: PLANNING AGENT
    # =================================================

    def planning_agent(self, user_data):

        prompt = f"""
        STAGE 1: LEARNING PLAN GENERATION

        Create a personalized learning plan using these details:

        Topic: {user_data['topic']}
        Current Level: {user_data['level']}
        Duration: {user_data['duration']}
        Daily Study Hours: {user_data['hours']}
        Learning Goals: {user_data['goals']}
        Preferred Learning Style: {user_data['style']}

        Your responsibilities:

        1. Understand the student's current knowledge.
        2. Define realistic learning objectives.
        3. Divide the topic into logical modules.
        4. Arrange modules in a progressive sequence.
        5. Create a weekly study schedule.
        6. Estimate time required for each module.
        7. Include revision and practice sessions.

        Important:

        - Respect the student's available study hours.
        - Avoid unnecessary or overly advanced topics.
        - Make the plan achievable.

        Return a detailed, well-structured Markdown learning plan.
        """

        return self.call_ai(
            "Planning Agent",
            prompt
        )

    # =================================================
    # STAGE 2: CONTENT GENERATION AGENT
    # =================================================

    def content_agent(self, user_data, plan):

        plan_context = self.limit_context(plan, 5000)

        prompt = f"""
        STAGE 2: STUDY CONTENT GENERATION

        USER PROFILE:
        {json.dumps(user_data, indent=2)}

        LEARNING PLAN FROM STAGE 1:
        {plan_context}

        Generate personalized study material based on the plan.

        Include:

        1. Introduction to the subject.
        2. Explanations of the main concepts.
        3. Important definitions.
        4. Examples for each major concept.
        5. Practical applications.
        6. Important points to remember.
        7. Common mistakes and misconceptions.
        8. A short summary for revision.

        Instructions:

        - Use language suitable for the student's level.
        - Explain difficult concepts in simple words.
        - Follow the learning plan.
        - Avoid unrelated topics.
        - Use headings and bullet points.
        - Make content useful for independent learning.

        Return complete study material in Markdown.
        """

        return self.call_ai(
            "Content Generation Agent",
            prompt
        )

    # =================================================
    # STAGE 3: ASSESSMENT AGENT
    # =================================================

    def assessment_agent(self, user_data, plan, content):

        # Limit previous agent outputs
        plan_context = self.limit_context(plan, 2500)

        content_context = self.limit_context(
            content,
            6500
        )

        prompt = f"""
        STAGE 3: ASSESSMENT GENERATION

        STUDENT LEVEL:
        {user_data['level']}

        TOPIC:
        {user_data['topic']}

        LEARNING PLAN:
        {plan_context}

        STUDY MATERIAL:
        {content_context}

        Create an assessment to evaluate student understanding.

        Include:

        1. 10 multiple-choice questions.
        2. 5 short-answer questions.
        3. 2 practical or application-based questions.
        4. A complete answer key.
        5. Brief explanations for MCQ answers.

        Requirements:

        - Questions must be based on the study material.
        - Match the student's current learning level.
        - Cover different modules.
        - Avoid duplicate questions.
        - Provide four options for each MCQ.
        - Clearly identify the correct answer.

        Return the assessment in structured Markdown.
        """

        return self.call_ai(
            "Assessment Agent",
            prompt,
            temperature=0.3
        )

    # =================================================
    # STAGE 4: REVIEW AGENT
    # =================================================

    def review_agent(
        self,
        user_data,
        plan,
        content,
        assessment
    ):

        # Limit all previous outputs
        plan_context = self.limit_context(
            plan,
            2000
        )

        content_context = self.limit_context(
            content,
            4500
        )

        assessment_context = self.limit_context(
            assessment,
            4000
        )

        prompt = f"""
        STAGE 4: QUALITY REVIEW

        Review the complete study pack.

        STUDENT REQUIREMENTS:
        {json.dumps(user_data, indent=2)}

        LEARNING PLAN:
        {plan_context}

        STUDY CONTENT:
        {content_context}

        ASSESSMENT:
        {assessment_context}

        Evaluate the following:

        1. Does the plan match the student's level?
        2. Is the study schedule realistic?
        3. Is the content aligned with the learning plan?
        4. Are explanations clear and understandable?
        5. Does the assessment cover the content?
        6. Are MCQ answers and answer keys consistent?
        7. Are there missing topics or repetitions?
        8. Is the overall study pack complete?

        Provide:

        - Overall quality score out of 10.
        - Identified problems.
        - Missing information.
        - Specific improvement recommendations.
        - A final review verdict.

        Be critical and honest.

        Return concise, actionable Markdown feedback.
        """

        return self.call_ai(
            "Review Agent",
            prompt,
            temperature=0.2
        )

    # =================================================
    # STAGE 5: REFINEMENT AGENT
    # =================================================

    def refinement_agent(
        self,
        user_data,
        plan,
        content,
        assessment,
        review
    ):

        # Limit all previous outputs
        plan_context = self.limit_context(
            plan,
            2000
        )

        content_context = self.limit_context(
            content,
            5000
        )

        assessment_context = self.limit_context(
            assessment,
            4000
        )

        review_context = self.limit_context(
            review,
            2500
        )

        prompt = f"""
        STAGE 5: FINAL REFINEMENT

        Improve the study pack using the review feedback.

        STUDENT REQUIREMENTS:
        {json.dumps(user_data, indent=2)}

        ORIGINAL LEARNING PLAN:
        {plan_context}

        ORIGINAL STUDY CONTENT:
        {content_context}

        ORIGINAL ASSESSMENT:
        {assessment_context}

        REVIEW FEEDBACK:
        {review_context}

        Your responsibilities:

        1. Correct issues identified in the review.
        2. Improve unclear explanations.
        3. Remove unnecessary repetition.
        4. Correct inconsistencies.
        5. Improve assessment quality.
        6. Verify answer keys against questions.
        7. Maintain alignment with student goals.
        8. Preserve useful original content.

        Produce the COMPLETE final study pack.

        Organize it into these sections:

        # Personalized Study Pack

        ## 1. Student Learning Profile
        ## 2. Learning Objectives
        ## 3. Personalized Study Plan
        ## 4. Detailed Study Material
        ## 5. Important Concepts and Key Takeaways
        ## 6. Practice Assessment
        ## 7. Answer Key and Explanations
        ## 8. Final Revision Checklist
        ## 9. Study Recommendations

        Return the complete final study pack in Markdown.
        Do not return only a list of changes.
        """

        return self.call_ai(
            "Refinement Agent",
            prompt,
            temperature=0.3
        )

    # =================================================
    # COMPLETE FIVE-STAGE WORKFLOW
    # =================================================

    def generate_study_pack(
        self,
        user_data,
        progress_callback=None
    ):

        results = {}

        try:

            # -----------------------------------------
            # STAGE 1: PLANNING
            # -----------------------------------------

            if progress_callback:

                progress_callback("Planning Agent")

            plan = self.planning_agent(user_data)

            if len(plan) < 100:

                raise WorkflowError(
                    "Planning output is incomplete."
                )

            results["plan"] = plan

            # -----------------------------------------
            # STAGE 2: CONTENT GENERATION
            # -----------------------------------------

            if progress_callback:

                progress_callback(
                    "Content Generation Agent"
                )

            content = self.content_agent(
                user_data,
                plan
            )

            if len(content) < 100:

                raise WorkflowError(
                    "Study content is incomplete."
                )

            results["content"] = content

            # -----------------------------------------
            # STAGE 3: ASSESSMENT
            # -----------------------------------------

            if progress_callback:

                progress_callback("Assessment Agent")

            assessment = self.assessment_agent(
                user_data,
                plan,
                content
            )

            if len(assessment) < 100:

                raise WorkflowError(
                    "Assessment output is incomplete."
                )

            results["assessment"] = assessment

            # -----------------------------------------
            # STAGE 4: REVIEW
            # -----------------------------------------

            if progress_callback:

                progress_callback("Review Agent")

            review = self.review_agent(
                user_data,
                plan,
                content,
                assessment
            )

            if len(review) < 50:

                raise WorkflowError(
                    "Review output is incomplete."
                )

            results["review"] = review

            # -----------------------------------------
            # STAGE 5: REFINEMENT
            # -----------------------------------------

            if progress_callback:

                progress_callback("Refinement Agent")

            final_pack = self.refinement_agent(
                user_data,
                plan,
                content,
                assessment,
                review
            )

            if len(final_pack) < 200:

                raise WorkflowError(
                    "Final study pack is incomplete."
                )

            results["final_pack"] = final_pack

            results["status"] = "success"

            return results

        except WorkflowError:
            raise

        except Exception as e:

            raise WorkflowError(
                f"Workflow execution failed: {str(e)}"
            ) from e
