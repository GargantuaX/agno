"""
Yir Tools
=============================

Demonstrates Yir image and video generation tools.

Yir is an image and video API router: one API key reaches many models, such as
GPT Image, Nano Banana, Seedream, Veo, Kling and Seedance. The toolkit submits a
generation job, polls it until it finishes, and returns the result as an Image
or Video artifact. Result URLs are short-lived signed links.

Setup:
    export YIR_API_KEY=***

Prompts to try:
    - "Generate an image of a lighthouse on a stormy coast"
    - "Create a short video of a paper boat crossing a moonlit lake"
"""

from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno.tools.yir import YirTools

# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------

yir_agent = Agent(
    name="Yir Media Generator Agent",
    model=OpenAIResponses(id="gpt-5.6-luna"),
    tools=[
        YirTools(
            image_model="google/nano-banana-2",
            video_model="google/veo-3.1-lite-generate-001",
            # Optional cap on each job's charge in USD.
            max_cost="0.50",
        )
    ],
    description="You are an AI agent that can generate images and videos using the Yir API.",
    instructions=[
        "When the user asks you to create an image, use the `generate_image` tool.",
        "When the user asks you to create a video, use the `generate_video` tool.",
        "Return the URL as raw to the user.",
        "Don't convert the media URL to markdown or anything else.",
    ],
    markdown=True,
)

# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    yir_agent.print_response("Generate an image of a lighthouse on a stormy coast")

    # ---------------------------------------------------------------------------
    # More Examples
    # ---------------------------------------------------------------------------

    # Any Yir model id can be passed per call, for example a different video model.
    # yir_agent.print_response(
    #     "Create a short video of a paper boat crossing a moonlit lake using bytedance/seedance-2.0-fast"
    # )
