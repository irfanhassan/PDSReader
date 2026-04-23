from __future__ import annotations

from dataclasses import dataclass, field

from openai import OpenAI

import config


@dataclass
class ConversationTurn:
    user:      str
    assistant: str


class OpenAIService:
    def __init__(self, api_key: str) -> None:
        self._client = OpenAI(api_key=api_key)

    def ask_with_rag(
        self,
        chunks: list[str],
        question: str,
        history: list[ConversationTurn],
    ) -> str:
        context = "\n\n---\n\n".join(chunks)
        system  = config.SYSTEM_PROMPT.replace("{context}", context)

        messages: list[dict] = [{"role": "system", "content": system}]
        for turn in history:
            messages.append({"role": "user",      "content": turn.user})
            messages.append({"role": "assistant", "content": turn.assistant})
        messages.append({"role": "user", "content": question})

        response_text = ""
        stream = self._client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                print(delta, end="", flush=True)
                response_text += delta

        history.append(ConversationTurn(user=question, assistant=response_text))
        return response_text
