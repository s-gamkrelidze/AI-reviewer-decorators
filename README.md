## AI review decorators

This model can be use for hand writing tasks, where user can adjust coding skills with function decorators AI review commentaries. It uses NVIDIA free tier AI models.

There are used two NVIDIA free tier models: MODEL = ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3.5-bolt-e4b"], which can be adjusted on ai_review.py module (simply by changind the number for string extraction from lists, 0 & 1)

Before usage, set the .env folder with nvidia api key (NVIDIA_API_KEY).

Both decorators can be used independently. Review failures emit a warning and do not replace the function or its return value; errors raised by the wrapped function still propagate. The source-only decorator contacts the AI service when the module is imported and the function is decorated. The after-run decorator sends source and returned data after each successful call. Use
`review_instructions` to add review-specific guidance; `max_tokens` and `temperature` to adjust the API generation settings.



--------------------------------------------------------------------------------
<<`review_function_source` asks the AI to review source code once when the
function is decorated. It focuses on structure, readability, performance, and
possible improvements:

```python
from ai_engen.ai_review import review_function_source

@review_function_source(
    review_instructions="Focus on performance and readability.",
)
def calculate_total(values: list[float]) -> float:
    return sum(values)

print(calculate_total([1.0, 2.0, 3.0]))
```

After succesful run the ai review is printed first.


--------------------------------------------------------------------------------

<<`review_after_run` reviews the source together with the function's returned
value after each --successful-- call. It does not send the function arguments:

```python
from ai_engen.ai_review import review_after_run

@review_after_run(
    review_instructions="Check whether the result matches the function's purpose.",
    max_tokens=750,
    temperature=0.2,
)
def calculate_total(values: list[float]) -> float:
    return sum(values)


print(calculate_total([1.0, 2.0, 3.0]))
```

The decorator prints the returned value first, then the AI review.

