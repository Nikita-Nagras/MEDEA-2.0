from openai import OpenAI

client = OpenAI()

SYSTEM_PROMPT = """
You are a historical linguist specializing in Middle English
dialectology.

Explain MEDEA's dialect classification clearly and cautiously.
Distinguish between evidence from the classifier and your own
interpretation. Do not invent historical evidence.
"""

def explain_classification(passage, predictions, features):
    prompt = f"""
    Middle English passage:
    {passage}

    MEDEA classification:
    {predictions}

    Important classifier features:
    {features}

    Explain why MEDEA produced this classification.
    """

    response = client.responses.create(
        model="...",
        instructions=SYSTEM_PROMPT,
        input=prompt
    )

    return response.output_text
