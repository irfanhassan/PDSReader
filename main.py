#!/usr/bin/env python3
"""
Travel Insurance PDS Q&A — RAG powered by OpenAI
"""

import sys

import config
from document_service import load_document, get_sample_pds
from openai_service import ConversationTurn, OpenAIService
from rag_service import RagService


def _banner() -> None:
    print("\033[96m============================================================")
    print("   Travel Insurance PDS Q&A  (RAG - powered by OpenAI)   ")
    print("============================================================\033[0m")
    print()


def _check_api_key(key: str) -> bool:
    if not key or key == "your-openai-api-key-here":
        print("\033[91mERROR: OpenAI API key is not configured.\033[0m")
        print()
        print("Set your API key using ONE of the following methods:")
        print("  1. Create a .env file with: OPENAI_API_KEY=sk-...")
        print("  2. Set environment variable: OPENAI_API_KEY=sk-...")
        return False
    return True


def _load_pds() -> str:
    print("Enter the path to your PDS document (.pdf or .txt),")
    print("or press Enter to use the built-in sample PDS: ", end="", flush=True)
    user_path = input().strip()

    if not user_path:
        print("\033[93mUsing built-in sample travel insurance PDS (Wanderlust Insurance).\033[0m")
        return get_sample_pds()

    try:
        print(f"Loading '{user_path}'...", end="", flush=True)
        text = load_document(user_path)
        print(" \033[92mDone.\033[0m")
        return text
    except FileNotFoundError:
        print(f"\033[91mFile not found: {user_path}\033[0m")
        sys.exit(1)
    except Exception as exc:
        print(f"\033[91m Failed: {exc}\033[0m")
        sys.exit(1)


def _build_index(rag: RagService, text: str) -> None:
    def on_progress(done: int, total: int) -> None:
        print(f"\rBuilding RAG index — embedding chunk {done}/{total}...", end="", flush=True)

    print()
    try:
        rag.build_index(text, on_progress=on_progress)
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(0)
    except Exception as exc:
        print(f"\n\033[91mFailed to build index: {exc}\033[0m")
        sys.exit(1)

    print(f"\r\033[92mRAG index ready — {rag.chunk_count} chunks indexed.          \033[0m")
    print()
    print("Ready! Ask any question about the travel insurance policy.")
    print("Type 'clear' to reset conversation history, or 'exit' to quit.")
    print()


def _qa_loop(rag: RagService, openai_svc: OpenAIService) -> None:
    history: list[ConversationTurn] = []

    while True:
        try:
            print("\033[96mYou: \033[0m", end="", flush=True)
            question = input().strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() == "exit":
            break
        if question.lower() == "clear":
            history.clear()
            print("\033[93mConversation history cleared.\033[0m\n")
            continue

        print()
        try:
            results = rag.retrieve(question)

            scores_str = " ".join(f"{r.score:.3f}" for r in results)
            print(f"\033[90m[Retrieved {len(results)} chunk(s) — similarity scores: {scores_str}]\033[0m")

            chunks = [r.text for r in results]

            print("\033[92mAssistant: \033[0m", end="", flush=True)
            openai_svc.ask_with_rag(chunks, question, history)
            print("\n")

        except KeyboardInterrupt:
            print()
            break
        except Exception as exc:
            print(f"\033[91mError: {exc}\033[0m\n")

    print("Goodbye!")


def main() -> None:
    _banner()

    if not _check_api_key(config.OPENAI_API_KEY):
        sys.exit(1)

    pds_text  = _load_pds()
    rag       = RagService(config.OPENAI_API_KEY)
    openai_svc = OpenAIService(config.OPENAI_API_KEY)

    _build_index(rag, pds_text)
    _qa_loop(rag, openai_svc)


if __name__ == "__main__":
    main()
