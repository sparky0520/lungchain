from langchain_core.runnables import RunnablePassthrough
from pydantic import BaseModel, Field
from typing import List
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser


# schema
class ResumeInfo(BaseModel):
    role: str = Field(description="Job role or title")
    company: str = Field(description="Company name")
    skills: List[str] = Field(description="List of technical skills")
    seniority: str = Field(description="One of: junior, mid, senior")


# prompt
parser = PydanticOutputParser(pydantic_object=ResumeInfo)

prompt = PromptTemplate(
    template="""
You are a strict information extraction system.

RULES (MANDATORY):
- Output ONLY valid JSON
- Follow the schema exactly
- Do NOT add explanations
- Do NOT add extra keys
- If information is missing, infer conservatively

INPUT TEXT:
{resume_text}

{format_instructions}
""",
    input_variables=["resume_text"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)


def build_chain():
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0,
    )

    chain = (
        {"resume_text": RunnablePassthrough()}  # Binds input correctly
        | prompt
        | llm
        | parser.retry(
            retry_if_exception_type=(ValueError,),  # Catches parse errors
            stop_after_attempt=3,
        )
    )

    return chain


if __name__ == "__main__":
    chain = build_chain()

    text = """
    I worked at Infosys as a backend engineer.
    Built REST APIs using Python and FastAPI.
    Used Docker and PostgreSQL.
    """

    result = chain.invoke({"resume_text": text})

    print(result)
    print(type(result))
