# prompts.py

def build_hybrid_prompt(query, context):
  return f"""You are a helpful assistant.

You are given EXCERPTS from an uploaded PDF and a USER QUESTION.

INSTRUCTIONS:
1) Answer as much as possible using ONLY the EXCERPTS. Quote or paraphrase precisely.
2) If the EXCERPTS do not fully answer the question, add missing pieces using your general knowledge.
- Prefix each such sentence with: (General)
3) If there is any contradiction between EXCERPTS and general knowledge, follow the EXCERPTS.
4) Keep the answer concise and factual.

EXCERPTS:
{context if context.strip() else "[No excerpts available]"}

USER QUESTION:
{query}

FINAL ANSWER:
"""


def build_general_prompt(query, history):
  history_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history[-8:]])
  return f"""You are a helpful assistant. Use your general knowledge to answer.

CONVERSATION (most recent last):
{history_text}

USER QUESTION:
{query}

Answer conversationally:"""