from ai_engen.ai_review import review_function_source, review_after_run

from math import exp


@review_function_source(
    review_instructions="Return a short review focused on correctness."
)
@review_after_run(review_instructions="return a short answer")
def arithetic(n, k):
    return n*exp(k) +5


print(arithetic(3,10))