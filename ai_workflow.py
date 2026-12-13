
import os
import json
from groq import Groq, RateLimitError, APIConnectionError, APIStatusError


class WorkflowError(Exception):
    """Custom exception for AI workflow errors."""
    pass


class StudyPackWorkflow:

    def __init__(self, api_key, model="openai/gpt-oss-20b"):

        if not api_key:
            raise WorkflowError("Groq API key is missing.")

        self.client = Groq(api_key=api_key)
        self.model = model

    # -------------------------------------------------
    # COMMON AI FUNCTION
    # -------------------------------------------------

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
                max_completion_tokens=6000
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
            raise WorkflowError(
                f"{stage}: Groq API error ({e.status_code}). "
                "Please try again or check your API configuration."
            ) from e

        except Exception as e:
            raise WorkflowError(
                f"{stage} failed: {str(e)}"
            ) from e

    # -------------------------------------------------
    # STAGE 1: PLANNING AGENT
    # -------------------------------------------------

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

        return self.call_ai("Planning Agent", prompt)

    # -------------------------------------------------
    # STAGE 2: CONTENT GENERATION AGENT
    # -------------------------------------------------

    def content_agent(self, user_data, plan):

        prompt = f"""
        STAGE 2: STUDY CONTENT GENERATION

        USER PROFILE:
        {json.dumps(user_data, indent=2)}

        LEARNING PLAN FROM STAGE 1:
        {plan}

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
        - Follow the sequence of the learning plan.
        - Do not introduce unrelated topics.
        - Use headings and bullet points.
        - Make the content useful for independent learning.

        Return complete study material in Markdown.
        """

        return self.call_ai("Content Generation Agent", prompt)

    # -------------------------------------------------
    # STAGE 3: ASSESSMENT AGENT
    # -------------------------------------------------

    def assessment_agent(self, user_data, plan, content):

        prompt = f"""
        STAGE 3: ASSESSMENT GENERATION

        STUDENT LEVEL:
        {user_data['level']}

        LEARNING PLAN:
        {plan}

        STUDY MATERIAL:
        {content}

        Create an assessment to evaluate student understanding.

        Include:

        1. 10 multiple-choice questions.
        2. 5 short-answer questions.
        3. 2 practical or application-based questions.
        4. A complete answer key.
        5. Brief explanations for MCQ answers.

        Requirements:

        - Questions must be based on the generated material.
        - Match the student's current learning level.
        - Cover different modules.
        - Avoid duplicate questions.
        - Provide four options for each MCQ.
        - Clearly identify the correct answer in the answer key.

        Return the assessment in structured Markdown.
        """

        return self.call_ai("Assessment Agent", prompt)

    # -------------------------------------------------
    # STAGE 4: REVIEW AGENT
    # -------------------------------------------------

    def review_agent(self, user_data, plan, content, assessment):

        prompt = f"""
        STAGE 4: QUALITY REVIEW

        Review the complete study pack.

        STUDENT REQUIREMENTS:
        {json.dumps(user_data, indent=2)}

        LEARNING PLAN:
        {plan}

        STUDY CONTENT:
        {content}

        ASSESSMENT:
        {assessment}

        Evaluate the following:

        1. Does the plan match the student's level?
        2. Is the study schedule realistic?
        3. Is the content aligned with the learning plan?
        4. Are the explanations clear and understandable?
        5. Does the assessment cover the content?
        6. Are MCQ answers and answer keys consistent?
        7. Are there any missing topics or repetitions?
        8. Is the overall study pack complete?

        Provide:

        - Overall quality score out of 10.
        - Identified problems.
        - Missing information.
        - Specific improvement recommendations.
        - A final review verdict.

        Be critical and honest. Do not automatically approve
        incomplete or inconsistent content.
        """

        return self.call_ai("Review Agent", prompt)

    # -------------------------------------------------
    # STAGE 5: REFINEMENT AGENT
    # -------------------------------------------------

    def refinement_agent(
        self, user_data, plan, content, assessment, review
    ):

        prompt = f"""
        STAGE 5: FINAL REFINEMENT

        Improve the study pack using the review feedback.

        STUDENT REQUIREMENTS:
        {json.dumps(user_data, indent=2)}

        ORIGINAL LEARNING PLAN:
        {plan}

        ORIGINAL STUDY CONTENT:
        {content}

        ORIGINAL ASSESSMENT:
        {assessment}

        REVIEW FEEDBACK:
        {review}

        Your responsibilities:

        1. Correct issues identified in the review.
        2. Improve unclear explanations.
        3. Remove unnecessary repetition.
        4. Correct inconsistencies.
        5. Improve the assessment where required.
        6. Verify that answer keys match the questions.
        7. Maintain alignment with the student's goals.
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

    # -------------------------------------------------
    # COMPLETE MULTI-STAGE WORKFLOW
    # -------------------------------------------------

    def generate_study_pack(self, user_data, progress_callback=None):

        results = {}

        stages = [
            ("Planning", self.planning_agent),
        ]

        try:

            # STAGE 1: PLANNING

            if progress_callback:
                progress_callback("Planning Agent")

            plan = self.planning_agent(user_data)

            if len(plan) < 100:
                raise WorkflowError("Planning output is incomplete.")

            results["plan"] = plan

            # STAGE 2: CONTENT GENERATION

            if progress_callback:
                progress_callback("Content Generation Agent")

            content = self.content_agent(user_data, plan)

            if len(content) < 100:
                raise WorkflowError("Study content is incomplete.")

            results["content"] = content

            # STAGE 3: ASSESSMENT

            if progress_callback:
                progress_callback("Assessment Agent")

            assessment = self.assessment_agent(
                user_data, plan, content
            )

            if len(assessment) < 100:
                raise WorkflowError("Assessment output is incomplete.")

            results["assessment"] = assessment

            # STAGE 4: REVIEW

            if progress_callback:
                progress_callback("Review Agent")

            review = self.review_agent(
                user_data, plan, content, assessment
            )

            if len(review) < 50:
                raise WorkflowError("Review output is incomplete.")

            results["review"] = review

            # STAGE 5: REFINEMENT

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
