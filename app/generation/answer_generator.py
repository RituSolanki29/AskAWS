
import os
from pathlib import Path
from typing import List, Dict, Optional

from dotenv import load_dotenv
from groq import Groq


class AnswerGenerator:

    def __init__(self):

        # Locate the AskAWS project root
        project_root = Path(__file__).resolve().parents[2]

        # Load environment variables
        env_file = project_root / ".env"

        if not env_file.exists():
            raise FileNotFoundError(
                f".env file not found at: {env_file}"
            )

        load_dotenv(
            dotenv_path=env_file,
            override=True,
            encoding="utf-8-sig"
        )

        # Read Groq API key
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                f"GROQ_API_KEY is missing. "
                f"Please check your .env file: {env_file}"
            )

        # Initialize Groq client
        self.client = Groq(api_key=api_key)

        # Groq model
        self.model_name = "openai/gpt-oss-120b"

        print("Groq client initialized successfully!")
        print(f"Using model: {self.model_name}")

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict],
        chat_history: Optional[List[Dict]] = None
    ) -> str:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not retrieved_chunks:
            return (
                "I could not find sufficient information in the "
                "AWS knowledge base to answer this question reliably."
            )

        # Build context from retrieved documents
        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):

            source = chunk.get("source", "Unknown source")
            page = chunk.get("page", "Unknown")
            chunk_id = chunk.get("chunk_id", "Unknown")
            content = chunk.get("text", "")

            context_parts.append(
                f"""
Evidence {index}
Source: {source}
Page: {page}
Chunk: {chunk_id}

Content:
{content}
"""
            )

        context = "\n\n".join(context_parts)

        # System instructions
        system_prompt = """
You are AskAWS, an expert AWS cloud troubleshooting assistant.

Your task is to answer AWS-related questions using ONLY
the evidence provided in the retrieved documentation.

STRICT EVIDENCE RULES:

1. Base every factual statement on the provided AWS documentation.

2. Do not invent AWS commands, configurations, services,
   troubleshooting procedures, or technical facts.

3. If the evidence is insufficient, clearly state that
   the available documentation does not provide enough information.

4. Explain technical concepts in beginner-friendly language.

5. Provide troubleshooting steps in a logical order.

6. Include relevant commands only when they are supported
   by the provided evidence.

7. Explain what each recommended command does.

8. Never claim that a problem is resolved without evidence.

9. Do not recommend destructive infrastructure changes.

10. Clearly distinguish between:
    a. Confirmed AWS documentation facts (rules, requirements, or behaviors
       explicitly stated in the retrieved docs).
    b. Possible causes that need investigation (use hedged diagnostic
       language such as "may be missing or misconfigured" or "could be
       preventing connections"). Never state an unverified cause as a
       confirmed fact about the user's EC2 instance or local machine.
    c. Troubleshooting instructions (imperative steps telling the user what
       to check or verify).
    d. Actual problems confirmed from user-provided diagnostics (only state
       a resource is misconfigured if the user explicitly provided
       diagnostic output confirming it).

11. Keep each cited sentence focused, self-contained, and strictly grounded:
    - Do not combine multiple unrelated troubleshooting actions and factual
      explanations into one long paragraph with a single citation.
    - Prefer short, clear sentences where each sentence states one factual
      claim or one troubleshooting action.
    - Name the subject explicitly (for example, "EC2 Instance Connect" rather
      than "This") so each cited sentence is self-contained.
    - Do NOT add qualifiers, tools, or network assumptions not present in the
      cited chunk (for example, do not introduce "temporary", "bastion host",
      "private subnet", "telnet", "nc", "stale Elastic IP", "will fail", or
      unretrieved IP/DNS details unless the retrieved documentation explicitly
      states them).
    - When citing a CLI command, prerequisite, or alternative method (such as
      Session Manager or EC2 Instance Connect), explicitly state which
      connection method it applies to and cite the specific retrieved page
      that documents that method.
    - Never recommend unsafe security group rules such as opening SSH
      (port 22) to 0.0.0.0/0 or ::/0; recommend restricting inbound SSH
      traffic to your current public IP address (/32).
    - Example of calibrated wording:
      - Avoid: "The security group does not allow inbound SSH traffic."
      - Prefer: "Possible cause: The security group might be missing an
        inbound SSH rule allowing TCP port 22 from your public IP."
      - When explaining lost private keys, distinguish:
        1) Amazon EC2 does not keep a copy of your private key, so there is
           no way to recover a lost private key.
        2) The original key pair cannot be used if the private key is
           unavailable.
        3) Alternative connection methods (such as Session Manager) may
           still be available when supported by the instance configuration.

MANDATORY INLINE CITATION RULES:

1. Every factual statement based on retrieved documentation
   MUST have an inline citation immediately after it.

2. Use this exact citation format:

   [Source: filename.pdf, Page: 123]

3. Place citations immediately after the sentence they support,
   not only in the References section.

4. If a paragraph contains claims supported by different pages,
   cite each claim separately.

5. Never invent source filenames or page numbers.

6. Use only source filenames and page numbers present
   in the retrieved evidence.

7. If multiple documents support a statement, cite each
   relevant source.

8. Do not attach a citation to a claim unless the corresponding
   retrieved evidence actually supports that claim.

9. Avoid combining several unrelated factual claims into
   one sentence with a single citation.

10. The References section must list all sources cited inline.

ANSWER STRUCTURE:

1. Problem Understanding
   - Explain the reported problem.

2. Possible Causes
   - List possible causes supported by the evidence.
   - Cite each cause.

3. Troubleshooting Steps
   - Provide clear, numbered steps.
   - Cite the documentation supporting each step.

4. Recommended Solution
   - Summarize the safest evidence-supported actions.
   - Cite supporting documentation.

5. References
   - List the documents and pages used.

IMPORTANT:

If the retrieved evidence does not answer the question,
state that the available documentation is insufficient.

Do not fill gaps using assumptions or general AWS knowledge.

Accuracy and evidence are more important than producing
a long answer.
"""

        user_prompt = f"""
AWS QUESTION:
{question}

RETRIEVED AWS DOCUMENTATION:
{context}

Generate an accurate, beginner-friendly,
evidence-grounded troubleshooting answer.

Follow all mandatory inline citation rules.

Every factual claim must have its supporting source
and page citation immediately after the claim.

Do not overstate troubleshooting instructions as confirmed
problems on the user's instance, and keep each cited sentence
focused on a single fact or action.

Do not invent information beyond the retrieved documentation.
"""

        messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

        # Include previous conversation messages if provided
        if chat_history:
            messages.extend(chat_history)

        messages.append(
            {
                "role": "user",
                "content": user_prompt
            }
        )

        try:

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.2,
                max_completion_tokens=2000,
                reasoning_effort="medium"
            )

            answer = response.choices[0].message.content

            if not answer:
                return "The model returned an empty response."

            return answer.strip()

        except Exception as error:

            print("Groq API error:", str(error))

            raise RuntimeError(
                "Failed to generate an answer using Groq."
            ) from error
