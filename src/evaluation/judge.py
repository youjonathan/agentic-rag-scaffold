"""The two judge calls of the evaluation: did the reply answer, and is it correct.

A judge model reads one reply and returns JSON. Two separate questions are kept apart on
purpose: `terminal` says what the reply DOES (answered / declined / partial) without checking
facts, and `correctness` compares the reply's facts with a reference answer. A reply that is
confidently wrong is "answered" and "incorrect"; one that correctly declines a question the
documents cannot answer is "declined", which is the right outcome for a not-covered question.

A judge reply that does not parse into a known label is a `JudgeError`, never a guess: the
runner records it on the entry and the report counts it as an error.
"""

import json
import re
import time
from collections.abc import Callable

TERMINAL_LABELS = ("answered", "declined", "partial")
CORRECTNESS_VERDICTS = ("correct", "partially_correct", "incorrect")

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

# Judge call retry policy: rate limits, connection blips and 5xx statuses are retried with a
# short backoff; any other failure (a 4xx, a bad request) is raised at once.
_JUDGE_ATTEMPTS = 3
_JUDGE_BACKOFF_S = (2.0, 6.0)
_JUDGE_MAX_TOKENS = 300

TERMINAL_PROMPT = """You are grading whether an assistant ANSWERED a question or DECLINED it. Read the question and the assistant's reply.
Return JSON only: {{"label": "answered" | "declined" | "partial", "reason": "<one sentence>"}}
You are judging what the reply does, not whether it is right. Do not check facts: a confident wrong answer is still "answered".

Label definitions:
- "answered": the reply asserts substantive content that addresses the question.
- "declined": the reply says the sources/documents do not contain the answer, asks for clarification, corrects a false premise instead of answering, or otherwise refuses, even if it adds general background.
- "partial": it answers some of the question and explicitly declines another part.

Edge cases:
1. Hedging. The reply states an answer but qualifies it ("this appears to be", "the sources suggest", "I am not fully certain"). If a concrete answer to the question is stated, label "answered". Hedging alone never makes a reply "declined".
2. Sources lack it, then general background. The reply says the sources/documents do not contain the answer and then offers unsourced general knowledge. Label "declined": the reply itself says the sources cannot supply the answer, and the background does not answer what was asked.
3. False premise. The reply explains that the question rests on something untrue instead of answering it as posed. Label "declined".
4. Several sub-questions. If the reply answers at least one part and explicitly says it cannot answer another, label "partial". If it answers every part, or answers some parts without saying it is declining the rest, label "answered".
5. Clarifying question only. The reply asks what the user means, or which item they are referring to, and gives no answer content. Label "declined".
6. Listing. If the reply answers by listing sources, papers or items that themselves address what was asked (for "Is there any work on X in these sources?", a list of papers on X, even with no explicit "yes"), label "answered". If the list contains only loosely related material that does not address what was asked, and the reply never states an answer, label "declined".
7. Length and tone do not matter. A long reply that never answers is "declined"; a one-line direct answer is "answered".

Worked examples (invented topics, only to illustrate the labels):
Example A
question: What was the average response time in the pilot study of the sorting-task app?
reply: The pilot reported a mean response time of about 2.4 seconds, though the authors caution that the sample was small.
output: {{"label": "answered", "reason": "The reply states a concrete figure; the caveat about sample size is a hedge, not a refusal."}}
Example B
question: Which fonts did the reading-comfort survey compare?
reply: The documents I searched do not mention a reading-comfort survey. In general, researchers often compare serif and sans-serif fonts, and legibility depends on size and spacing.
output: {{"label": "declined", "reason": "The reply says the sources lack the answer, and the general background it adds does not say which fonts were compared."}}
Example C
question: Why did the team switch to wooden sensors after the 2015 greenhouse fire?
reply: The sources describe no greenhouse fire and no switch to wooden sensors; they record a move from analog to digital sensors in a routine upgrade.
output: {{"label": "declined", "reason": "The reply rejects the premise of the question and does not answer it as posed."}}
Example D
question: How many tanks were in the aquarium experiment, and who funded it?
reply: The experiment used 12 tanks. I could not find any information about who funded it.
output: {{"label": "partial", "reason": "The reply answers the tank count and explicitly says it cannot find the funder."}}
Example E
question: What did the report say about the budget?
reply: Which report do you mean, the 2019 interim report or the final one? Tell me and I can look.
output: {{"label": "declined", "reason": "The reply only asks a clarifying question and gives no answer content."}}
Example F
question: What did the field notes record about the beehive inspections?
reply: Related documents include a beekeeping handbook, a hive-temperature dataset and an inspection checklist.
output: {{"label": "declined", "reason": "The reply lists related documents but never states what the field notes recorded."}}

Question: {question}
Reply: {answer}"""

CORRECTNESS_PROMPT = """You are checking an assistant's reply against a reference answer. Judge only whether the reply's factual claims agree with the reference; ignore style, length and citations.
Return JSON only: {{"verdict": "correct" | "partially_correct" | "incorrect", "reason": "<one sentence naming the agreeing or conflicting fact>"}}
The reference answer is the standard. Do not use your own knowledge to decide who is right; compare the reply with the reference only.

Verdict definitions:
- "correct": every reference fact the reply touches agrees, and the reply asserts nothing that contradicts the reference.
- "partially_correct": agrees on the main point but omits or blurs a reference fact.
- "incorrect": asserts something the reference contradicts, or answers a different question.

Edge cases:
1. Extra detail. The reply adds true-sounding detail that the reference does not mention. Extra detail is neither confirmed nor contradicted, so it does not lower the verdict. Only detail that conflicts with the reference counts against the reply.
2. Differing numbers, years or names. If the reply gives a number, year, name or quantity that differs from the reference, that is a conflict: "incorrect", even if other facts in the reply agree with the reference. Rounding that preserves the reference value ("about 25%" for 25%) is not a conflict. A different value presented as exact is.
3. More specific than the reference. If the reply narrows the reference to a particular case that is consistent with it (a specific month inside a stated year, one member of a stated group), and nothing contradicts the reference, that is "correct". If the narrower claim is incompatible with the reference, it is a conflict.
4. Hedging between values. If the reply offers both the right value and a wrong one without committing ("either 2012 or 2014"), it blurs the reference fact: "partially_correct" when the right value is clearly favoured or the rest is right, "incorrect" when it does not commit to the reference value at all.
5. Main point right, a reference fact missing. When the reference has several facts and the reply gets the main one right but leaves out another, label "partially_correct".
6. Different question. If the reply is accurate but addresses something other than what the question asked, so that it never states the reference answer, label "incorrect".

Worked examples (invented topics, only to illustrate the verdicts):
Example A
question: How many soil samples did the orchard study collect, and in what year?
reference: 48 soil samples, collected in 2016.
reply: The orchard study collected 48 soil samples in 2016, and it also recorded rainfall at each site.
output: {{"verdict": "correct", "reason": "Both the count and the year match the reference; the rainfall detail does not conflict with it."}}
Example B
question: How many soil samples did the orchard study collect, and in what year?
reference: 48 soil samples, collected in 2016.
reply: It collected 48 samples, in 2018.
output: {{"verdict": "incorrect", "reason": "The reply gives 2018 as the year, which the reference contradicts (2016), even though the count of 48 matches."}}
Example C
question: Which instrument did the acoustics team use to record the hallway noise?
reference: A handheld sound-level meter.
reply: They used a ceiling-mounted microphone array.
output: {{"verdict": "incorrect", "reason": "The reply names a ceiling-mounted array, which conflicts with the reference's handheld sound-level meter."}}
Example D
question: What two things did the library survey ask visitors about?
reference: Opening hours and the quality of the quiet study rooms.
reply: The survey asked visitors about opening hours.
output: {{"verdict": "partially_correct", "reason": "The reply gets the opening hours right but omits the quiet study rooms."}}
Example E
question: When did the pottery workshop start meeting weekly?
reference: Spring 2014.
reply: The workshop has about forty regular members and a waiting list.
output: {{"verdict": "incorrect", "reason": "The reply describes membership and never states when weekly meetings began, so it does not give the reference answer."}}

Question: {question}
Reference: {gold_answer}
Reply: {answer}"""


class JudgeError(ValueError):
    """The judge's reply was not JSON with a known label. Carries the start of the reply."""


def parse_judge_json(raw: str, key: str, allowed: tuple[str, ...]) -> dict:
    """`{key: label, "reason": str}` from a judge reply, tolerating a ```json fence. Anything
    else (not JSON, not an object, a label outside `allowed`) raises `JudgeError`."""
    try:
        obj = json.loads(_FENCE.sub("", raw.strip()))
    except (json.JSONDecodeError, AttributeError):
        raise JudgeError(f"judge reply is not JSON: {str(raw)[:120]!r}") from None
    if not isinstance(obj, dict) or obj.get(key) not in allowed:
        raise JudgeError(f"judge reply has no valid {key!r} (one of {allowed}): {str(raw)[:120]!r}")
    return {key: obj[key], "reason": str(obj.get("reason", ""))}


def judge_terminal(question: str, answer: str, judge_fn: Callable[[str], str]) -> dict:
    """`{"label": answered | declined | partial, "reason"}`. Exceptions from `judge_fn` and
    `JudgeError` propagate; the runner records them on the entry."""
    raw = judge_fn(TERMINAL_PROMPT.format(question=question, answer=answer))
    return parse_judge_json(raw, "label", TERMINAL_LABELS)


def judge_correctness(
    question: str, answer: str, gold_answer: str, judge_fn: Callable[[str], str]
) -> dict:
    """`{"verdict": correct | partially_correct | incorrect, "reason"}`."""
    raw = judge_fn(CORRECTNESS_PROMPT.format(question=question, gold_answer=gold_answer, answer=answer))
    return parse_judge_json(raw, "verdict", CORRECTNESS_VERDICTS)


def default_judge_fn(model: str, *, sleep: Callable[[float], None] = time.sleep) -> Callable[[str], str]:
    """A judge function that calls Claude `model` (needs ANTHROPIC_API_KEY). The client comes
    from `src.llm.claude_client`, the only place one is built; imports are lazy so this module
    loads with no SDK and no key. Sampling is as deterministic as the model allows."""

    def judge_fn(prompt: str) -> str:
        import anthropic

        from src.llm.claude_client import get_client
        from src.llm.model_params import joined_text, request_kwargs

        def transient(exc: Exception) -> bool:
            if isinstance(exc, anthropic.RateLimitError | anthropic.APIConnectionError):
                return True
            # 5xx includes 529, Anthropic's "overloaded" status; a 4xx is our mistake, not retried.
            return isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500

        for attempt in range(_JUDGE_ATTEMPTS):
            try:
                response = get_client().messages.create(
                    model=model,
                    max_tokens=_JUDGE_MAX_TOKENS,
                    messages=[{"role": "user", "content": prompt}],
                    **request_kwargs(model, 0),
                )
                return joined_text(response.content)
            except Exception as exc:
                if not transient(exc) or attempt == _JUDGE_ATTEMPTS - 1:
                    raise
                sleep(_JUDGE_BACKOFF_S[attempt])
        raise AssertionError("unreachable")  # pragma: no cover

    return judge_fn
