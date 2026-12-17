
from __future__ import annotations

import inspect
import time
import warnings
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar, overload

from ai_engen.ai_client import MODEL, create_ai_client


P = ParamSpec("P")
R = TypeVar("R")

MODEL_NAME = MODEL[1]

SOURCE_REVIEW_PROMPT = """
Review only the Python source code. Focus on structure, readability,
performance, and actionable improvements. Do not assume runtime behavior.

1. Summary: Brief overview and overall code health.
2. Potential issues: Ordered by severity. Label each [Definite]
   or [Possible] and explain why.
3. Improvement suggestions: Specific actionable changes.
"""

OUTPUT_REVIEW_PROMPT = """
Review the Python source code together with the observed return value.
Use the return value only as evidence from this one execution; do not infer
behavior for other inputs. Summarize what the function appears to do, how well
the observed result matches that purpose, potential errors or error-handling
gaps visible in the source, and specific improvements.
"""


def get_source(function: Callable) -> str:
    try:
        return inspect.getsource(function)
    except (OSError, TypeError) as error:
        raise ValueError(
            f"Cannot retrieve source for {function.__qualname__}."
        ) from error


def build_prompt(
    function_name: str,
    source: str,
    instructions: str | None = None,
    output: str | None = None,
) -> str:

    prompt = (
        f"Review this function's source only.\n"
        f"Function: {function_name}\n"
        f"```python\n{source}\n```"
    )

    if output is not None:
        prompt += f"\nObserved return value:\n```text\n{output}\n```"

    if instructions:
        prompt += f"\nAdditional instructions:\n{instructions}"

    return prompt


def request_review(
    prompt: str,
    *,
    retries: int = 3,
    retry_delay: float = 1.0,
    max_tokens: int = 1000,
    temperature: float = 0.5,
    system_prompt: str = SOURCE_REVIEW_PROMPT,
) -> str:

    if retries < 1:
        raise ValueError("retries must be at least 1.")

    if retry_delay < 0:
        raise ValueError("retry_delay cannot be negative.")

    for attempt in range(retries):
        client = None
        try:
            client = create_ai_client()
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )

            if not response.choices:
                raise RuntimeError("AI returned no review choices.")

            content = response.choices[0].message.content

            if content is None or not content.strip():
                raise RuntimeError("AI returned an empty review.")

            return content

        except Exception as error:
            if attempt == retries - 1:
                raise RuntimeError(
                    f"Review failed after {retries} attempts."
                ) from error

            time.sleep(retry_delay * (2 ** attempt))
        finally:
            if client is not None:
                client.close()

    raise RuntimeError("Review did not complete.")



def review_after_run(
    function: Callable[P, R] | None = None,
    *,
    retries: int = 3,
    retry_delay: float = 1.0,
    max_tokens: int = 1000,
    temperature: float = 0.5,
    review_instructions: str | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:

    def decorate(target: Callable[P, R]) -> Callable[P, R]:
        try:
            source = get_source(target)
        except Exception as error:
            warnings.warn(
                f"AI review skipped for {target.__qualname__}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            return target

        @wraps(target)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            result = target(*args, **kwargs)
            print(result)

            try:
                prompt = build_prompt(
                    target.__qualname__,
                    source,
                    instructions=review_instructions,
                    output=repr(result),
                )
                report = request_review(
                    prompt,
                    retries=retries,
                    retry_delay=retry_delay,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system_prompt=OUTPUT_REVIEW_PROMPT,
                )
                print(f"\nAI runtime review: {target.__qualname__}\n{report}\n")
            except Exception as error:
                warnings.warn(
                    f"AI review failed for {target.__qualname__}: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )

            return result

        return wrapped

    return decorate(function) if function is not None else decorate


def review_function_source(
    function: Callable[P, R] | None = None,
    *,
    retries: int = 3,
    retry_delay: float = 1.0,
    max_tokens: int = 1000,
    temperature: float = 0.5,
    review_instructions: str | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Review a function's source once when it is decorated, then leave it unchanged."""

    def decorate(target: Callable[P, R]) -> Callable[P, R]:
        try:
            source = get_source(target)
            prompt = build_prompt(
                target.__qualname__,
                source,
                instructions=review_instructions,
            )
            report = request_review(
                prompt,
                retries=retries,
                retry_delay=retry_delay,
                max_tokens=max_tokens,
                temperature=temperature,
                system_prompt=SOURCE_REVIEW_PROMPT,
            )
            print(f"\nAI source review: {target.__qualname__}\n{report}\n")
        except Exception as error:
            warnings.warn(
                f"AI source review failed for {target.__qualname__}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )

        return target

    return decorate(function) if function is not None else decorate
