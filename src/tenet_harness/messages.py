"""User-facing runtime texts, injectable so applications choose the language."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Messages:
    """User-facing runtime texts. Applications inject their own language; codes stay stable."""

    empty_message: str = "The message is empty."
    idempotency_conflict: str = "The run ID was already used with a different message."
    other_agent: str = "The conversation belongs to another agent."
    busy: str = "A response is already in progress."
    wait_for_run: str = "Wait for the current response to finish."
    run_failed: str = "The response could not be completed. Check the model provider and execution limits."
    model_unavailable: str = "The model is unavailable right now. Try again in a moment."
    model_retry: str = "The model is busy; retrying."
    planning_failed: str = "The research could not be planned. Rephrase the request or try another model."
    run_not_found: str = "No such run."
    not_resumable: str = "Only interrupted research runs can be resumed."
    cancelled: str = "Stopped. Actions already performed are kept."
    memory_queue_full: str = "Memory not saved: queue is full."
    memory_failed: str = "The memory for this message could not be saved."
    loop_detected: str = "The agent was stopped because it kept repeating the same actions."
    budget_exceeded: str = "The agent was stopped because it reached its token budget for this run."
    daily_budget_exceeded: str = "The daily token budget has been used up."
    approval_not_found: str = "No such approval request."
    approval_not_pending: str = "This approval request was already resolved."
    approval_pending: str = "This conversation is waiting for an approval decision."
    approval_stale: str = "This approval request is too old to act on."
