"""Question-answering strategies over a network trace.

Decomposition pipeline (``decomp``)::

    q --decompose--> {q_1..q_k} --answer(trace)--> {a_1..a_k} --g--> a

where ``g`` (:meth:`Pipeline.aggregate`, prompt ``AGGREGATION``) synthesizes
the final answer from the question and the (q_i, a_i) pairs only.

Variants (not in the paper) answering the critique that a blind ``g`` is a
straw man:

* ``decomp_trace``: same self-generated decomposition, but ``g`` also sees the
  trace (prompt ``AGGREGATION_TRACE``).
* ``decomp_oracle``: the expert reference sub-questions (``subquestions`` in
  questions.yaml) replace the generated ones; answered with the trace and
  aggregated by the original blind ``g``.
"""

import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate

from netexplainer.llm import prompts
from netexplainer.llm.client import LLMClient

logger = logging.getLogger(__name__)

STRATEGIES = (
    "direct",
    "cot",
    "decomp",
    "decomp_tools",
    "decomp_trace",
    "decomp_oracle",
    "mixed",
    "react",
)
DECOMP_STRATEGIES = ("decomp", "decomp_tools", "decomp_trace", "decomp_oracle")
# Questions answered directly by the ``mixed`` strategy (1-based indexes in
# questions.yaml): the simple retrieval questions Q1, Q2 and Q4 of the paper.
DEFAULT_MIXED_DIRECT = (1, 2, 4)
REACT_MAX_STEPS = 8

_FINAL = re.compile(r"Final Answer:\s*(.*)", re.DOTALL | re.IGNORECASE)
_ACTION = re.compile(r"Action:\s*(\w+)\s*\[(.*)\]", re.IGNORECASE)


@dataclass
class PipelineResult:
    final_answer: str
    decomposed: bool = False
    subquestions: list[str] = field(default_factory=list)
    intermediate_answers: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)  # ReAct Thought/Action/Observation
    # "generated" (by the model) or "reference" (expert, decomp_oracle)
    subquestions_source: str | None = None


def uses_decomposition(
    strategy: str,
    question_index: int,
    direct_questions: Iterable[int] = DEFAULT_MIXED_DIRECT,
) -> bool:
    """Whether ``strategy`` decomposes the question at 1-based ``question_index``."""
    if strategy == "mixed":
        return question_index not in set(direct_questions)
    return strategy in DECOMP_STRATEGIES


class Pipeline:
    def __init__(
        self,
        client: LLMClient,
        trace: str,
        model_label: str = "",
        request_delay: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        react_max_steps: int = REACT_MAX_STEPS,
    ):
        """
        Args:
            client: LLM client (tools are configured there).
            trace: the network trace rendered as text.
            model_label: used only for logging.
            request_delay: seconds to wait before each answering/aggregation
                call (rate limiting of remote APIs; 2.5 s for Google in the
                paper, 0 for local backends).
        """
        self.client = client
        self.trace = trace
        self.model = model_label
        self.request_delay = request_delay
        self._sleep = sleep
        self.react_max_steps = react_max_steps

    def _call(self, template: str, **values) -> str:
        messages = ChatPromptTemplate.from_template(template).format_messages(**values)
        return self.client.invoke(messages)

    def _pause(self) -> None:
        if self.request_delay:
            self._sleep(self.request_delay)

    def decompose(self, question: str) -> list[str]:
        """Generate the sub-questions of ``question`` (one per non-empty line)."""
        text = self._call(prompts.DECOMPOSITION, question=question)
        subquestions = [q.strip() for q in text.split("\n") if q.strip()]
        logger.debug(
            f"Model: {self.model}, Question: {question}, Sub-questions generated: {subquestions}"
        )
        return subquestions

    def answer(self, question: str, template: str = prompts.ANSWER) -> str:
        """Answer ``question`` looking at the trace."""
        self._pause()
        answer = self._call(template, traces=self.trace, question=question)
        logger.debug(f"Model: {self.model}, Question: {question}, Answer: {answer}")
        return answer

    def aggregate(
        self, question: str, subquestions: list, answers: list, trace: bool = False
    ) -> str:
        """Aggregation function g(q, {(q_i, a_i)}) -> final answer.

        With ``trace=True`` g also receives the trace (``AGGREGATION_TRACE``).
        """
        self._pause()
        context = prompts.format_qa_pairs(subquestions, answers)
        if trace:
            final_answer = self._call(
                prompts.AGGREGATION_TRACE,
                context=context,
                question=question,
                traces=self.trace,
            )
        else:
            final_answer = self._call(
                prompts.AGGREGATION, context=context, question=question
            )
        logger.debug(
            f"Model: {self.model}, Question: {question}, Final answer: {final_answer}"
        )
        return final_answer

    def run_decomposed(
        self,
        question: str,
        subquestions: list[str] | None = None,
        aggregate_with_trace: bool = False,
    ) -> PipelineResult:
        """Decompose (or use the given ``subquestions``), answer, aggregate."""
        source = "generated" if subquestions is None else "reference"
        if subquestions is None:
            subquestions = self.decompose(question)
        subquestions = list(subquestions)
        answers = [self.answer(sq) for sq in subquestions]
        final = self.aggregate(question, subquestions, answers, aggregate_with_trace)
        return PipelineResult(
            final, True, subquestions, answers, subquestions_source=source
        )

    def _tool_observation(self, text: str) -> str:
        """Run the Action of a ReAct step (calculator) and return the observation."""
        match = _ACTION.search(text)
        if self.client.tool_mode == "none" or not match:
            return "Error: no valid tool action. Give the Final Answer."
        try:
            return self.client.run_tool(match[1], match[2].strip())
        except Exception as e:  # numexpr syntax errors etc. go back to the model
            return f"Error: {e}"

    def run_react(self, question: str) -> PipelineResult:
        """ReAct loop (Thought/Action/Observation) over the full trace.

        At most ``react_max_steps`` model calls; if none gives a Final Answer,
        one last call forces it. A reply with neither Action nor Final Answer
        is taken as the answer.
        """
        tools = (
            prompts.REACT_NO_TOOLS
            if self.client.tool_mode == "none"
            else prompts.REACT_TOOLS
        )
        steps: list[str] = []
        for step in range(self.react_max_steps + 1):
            self._pause()
            last = step == self.react_max_steps
            scratchpad = "\n".join(steps)
            if last:
                scratchpad += "\nThought: I must answer now.\nFinal Answer:"
            messages = ChatPromptTemplate.from_template(prompts.REACT).format_messages(
                tools=tools,
                question=question,
                traces=self.trace,
                scratchpad=scratchpad,
            )
            text = self.client.invoke_plain(messages)
            text = re.split(r"\n\s*Observation:", text)[0].strip()
            final = _FINAL.search(text)
            if final or last or not _ACTION.search(text):
                answer = final[1].strip() if final else text
                steps.append(f"Final Answer: {answer}")
                return PipelineResult(answer, steps=steps)
            steps += [text, f"Observation: {self._tool_observation(text)}"]
        raise AssertionError("unreachable")

    def run(
        self,
        strategy: str,
        question: str,
        question_index: int,
        direct_questions: Iterable[int] = DEFAULT_MIXED_DIRECT,
        reference_subquestions: list[str] | None = None,
    ) -> PipelineResult:
        """Answer ``question`` (1-based ``question_index``) with ``strategy``.

        ``decomp_tools`` behaves as ``decomp``: tools are enabled in the client.
        ``direct`` is the question as is (prompt ANSWER); ``cot`` is the same
        question with zero-shot "Let's think step by step" (prompt COT), in a
        single call; ``react`` runs :meth:`run_react`. ``decomp_trace``
        aggregates with the trace; ``decomp_oracle`` uses
        ``reference_subquestions`` (required) instead of generating them.
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}, expected {STRATEGIES}")
        if strategy == "react":
            return self.run_react(question)
        if strategy == "decomp_oracle":
            if not reference_subquestions:
                raise ValueError(f"No reference sub-questions for {question!r}")
            return self.run_decomposed(question, subquestions=reference_subquestions)
        if strategy == "decomp_trace":
            return self.run_decomposed(question, aggregate_with_trace=True)
        if uses_decomposition(strategy, question_index, direct_questions):
            return self.run_decomposed(question)
        if strategy == "cot":
            return PipelineResult(self.answer(question, template=prompts.COT))
        return PipelineResult(self.answer(question))
