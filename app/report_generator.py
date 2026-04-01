def generate_report(qa, text):

    prompt = f"""
    You are an insurance analyst.

    Based on the following data, generate a structured report:

    {text}

    Include:
    - Incident Summary
    - Damage Assessment
    - Estimated Cost
    - Risk Level
    """

    response = qa.invoke(prompt)
    return response["result"]