import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from ai_engen.ai_review import review_after_run, review_function_source


class AIReviewDecoratorTests(unittest.TestCase):
    def test_review_after_run_retries_failed_review(self) -> None:
        request_options = {}
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: (
                        request_options.update(kwargs)
                        or SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="Summary: retried."
                                    )
                                )
                            ]
                        )
                    )
                )
            ),
            close=lambda: None,
        )

        @review_after_run(
            retries=5,
            retry_delay=0.25,
            max_tokens=750,
            temperature=0.2,
            review_instructions="Focus on edge cases.",
        )
        def add(a: int, b: int) -> int:
            return a + b

        with (
            patch(
                "ai_engen.ai_review.create_ai_client",
                side_effect=[RuntimeError("temporary failure"), client],
            ),
            patch("ai_engen.ai_review.time.sleep") as sleep,
            redirect_stdout(io.StringIO()),
        ):
            result = add(2, 3)

        self.assertEqual(result, 5)
        sleep.assert_called_once_with(0.25)
        self.assertEqual(request_options["max_tokens"], 750)
        self.assertEqual(request_options["temperature"], 0.2)
        self.assertIn(
            "Focus on edge cases.",
            request_options["messages"][1]["content"],
        )

    def test_source_review_runs_once_when_decorated(self) -> None:
        captured_request = {}
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: (
                        captured_request.update(kwargs)
                        or SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="Summary: okay.")
                                )
                            ]
                        )
                    )
                )
            ),
            close=lambda: None,
        )

        with (
            patch("ai_engen.ai_review.create_ai_client", return_value=client),
            redirect_stdout(io.StringIO()),
        ):
            @review_function_source(
                review_instructions="Focus on input validation."
            )
            def add(a: int, b: int) -> int:
                return a + b

            self.assertEqual(add(2, 3), 5)

        sent_content = "\n".join(
            message["content"] for message in captured_request["messages"]
        )
        self.assertIn("def add", sent_content)
        self.assertIn("Focus on input validation.", sent_content)
        self.assertNotIn("Observed return value", sent_content)

    def test_retries_failed_review(self) -> None:
        request_options = {}
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: (
                        request_options.update(kwargs)
                        or SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="Summary: retried.")
                                )
                            ]
                        )
                    )
                )
            ),
            close=lambda: None,
        )

        with (
            patch(
                "ai_engen.ai_review.create_ai_client",
                side_effect=[RuntimeError("temporary failure"), client],
            ),
            patch("ai_engen.ai_review.time.sleep") as sleep,
            redirect_stdout(io.StringIO()),
        ):
            @review_function_source(retries=2, retry_delay=0.25)
            def decorated_add(a: int, b: int) -> int:
                return a + b

            self.assertEqual(decorated_add(1, 2), 3)
        sleep.assert_called_once_with(0.25)

    def test_reviews_source_and_result_without_sending_arguments(self) -> None:
        captured_request = {}
        closed = []
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: (
                        captured_request.update(kwargs)
                        or SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="Summary: sums values."
                                    )
                                )
                            ]
                        )
                    )
                )
            ),
            close=lambda: closed.append(True),
        )

        @review_after_run
        def text_length(value: str) -> int:
            return len(value)

        output = io.StringIO()
        with (
            patch("ai_engen.ai_review.create_ai_client", return_value=client),
            redirect_stdout(output),
        ):
            result = text_length("private-input-marker")

        self.assertEqual(result, len("private-input-marker"))
        self.assertIn("Summary: sums values.", output.getvalue())
        self.assertLess(
            output.getvalue().index(f"{result}\n"),
            output.getvalue().index("AI runtime review:"),
        )
        self.assertEqual(closed, [True])

        sent_messages = captured_request["messages"]
        sent_content = "\n".join(message["content"] for message in sent_messages)
        self.assertIn("def text_length", sent_content)
        self.assertIn(
            f"Observed return value:\n```text\n{result}\n```",
            sent_content,
        )
        self.assertNotIn("private-input-marker", sent_content)

    def test_review_failure_does_not_replace_function_result(self) -> None:
        @review_after_run(retries=1)
        def double(value: int) -> int:
            return value * 2

        with (
            patch(
                "ai_engen.ai_review.create_ai_client",
                side_effect=RuntimeError("service unavailable"),
            ),
            self.assertWarns(RuntimeWarning),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(double(4), 8)

    def test_function_error_propagates_without_requesting_review(self) -> None:
        @review_after_run
        def fail() -> None:
            raise ValueError("function failed")

        with (
            patch("ai_engen.ai_review.create_ai_client") as create_client,
            self.assertRaisesRegex(ValueError, "function failed"),
        ):
            fail()

        create_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
