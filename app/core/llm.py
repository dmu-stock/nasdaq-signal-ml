"""LLM 클라이언트 생성 헬퍼.

서비스 전반에서 `ChatOpenAI(model=settings.chat_model,
api_key=settings.openai_api_key, temperature=...)` 패턴이 반복되어
한 곳으로 모은다. 모델명·API 키 배선을 바꿀 때 여기만 고치면 된다.
동작은 기존 호출과 동일하며, temperature 와 추가 kwargs 만 호출부에서 지정한다.
"""
from __future__ import annotations

from langchain_openai import ChatOpenAI

from app.core.config import Settings


def build_chat_llm(settings: Settings, temperature: float = 0.0, **kwargs) -> ChatOpenAI:
    """공통 설정으로 ChatOpenAI 를 만든다.

    `.with_structured_output(...)` / `.bind_tools(...)` 등은 호출부에서
    반환값에 체이닝하면 된다.
    """
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,
        temperature=temperature,
        **kwargs,
    )
