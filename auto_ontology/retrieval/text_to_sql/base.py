# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Base Agent Class

This module provides the base class for all agents in the Omni system.
All agents should inherit from BaseAgent to ensure consistent behavior,
error handling, and observability.

Design Principles:
- Single Responsibility: Each agent has one clear purpose
- Error Handling: All agents handle errors gracefully
- State Management: Agents operate on AgentState and return state updates
- Observability: All agent executions are logged
- Testability: Agents can be tested independently
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, Any
from auto_ontology.retrieval.text_to_sql.state import AgentState

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Base class for all agents in the Omni system.

    All agents inherit from this class to ensure:
    - Consistent error handling
    - Standardized logging
    - State validation
    - Graceful degradation

    Usage:
        class MyAgent(BaseAgent):
            def execute(self, state: AgentState) -> Dict[str, Any]:
                # Agent logic here
                return {"path_state": {...}}
    """

    def __init__(self, agent_name: str, *, failure_decision: str | None = None):
        """
        Initialize the agent.

        Args:
            agent_name: Human-readable name for logging and debugging
        """
        self.agent_name = agent_name
        self.failure_decision = failure_decision
        self.logger = logging.getLogger(f"{__name__}.{agent_name}")

    @abstractmethod
    def execute(self, state: AgentState) -> Dict[str, Any]:
        """
        Execute the agent's main logic.

        This is the core method that all agents must implement.
        It receives the current state and returns state updates.

        Args:
            state: Current agent state

        Returns:
            Dictionary containing state updates. Should include:
            - "path_state": Updates to path_state (dict merge)
            - "messages": New messages to add (list)
            - "decision": Next routing decision (optional, str)
            - Other state fields as needed

        Raises:
            AgentExecutionError: If agent execution fails (caught by wrapper)
        """
        pass

    def validate_input(self, state: AgentState) -> bool:
        """
        Validate input state before execution.

        Override this method to add custom validation logic.
        Return False to skip execution (will log warning and return empty state).

        Args:
            state: Current agent state

        Returns:
            True if input is valid, False otherwise
        """
        return True

    def clean_failure_path_state(self, path_state: Dict[str, Any]) -> Dict[str, Any]:
        """Strip turn-scoped keys that must not survive a failed step."""
        return path_state

    def handle_error(self, error: Exception, state: AgentState) -> Dict[str, Any]:
        """
        Handle errors during agent execution.

        Override this method for custom error handling.
        Default behavior: Log error and return error state.

        Args:
            error: The exception that occurred
            state: Current agent state (may be partially modified)

        Returns:
            Error state to return (should include error information in path_state)
        """
        self.logger.error(
            f"Agent execution failed: {error}",
            exc_info=True,
            extra={
                "agent_name": self.agent_name,
            },
        )

        path_state = self.clean_failure_path_state(dict(state.get("path_state") or {}))
        path_state["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "agent": self.agent_name,
        }

        result: Dict[str, Any] = {"path_state": path_state}
        if self.failure_decision is not None:
            result["decision"] = self.failure_decision
        return result

    def log_execution_start(self, state: AgentState) -> None:
        """Log the start of agent execution."""
        self.logger.info(
            f"Executing agent: {self.agent_name}",
            extra={"agent_name": self.agent_name},
        )

    def log_execution_end(self, state: AgentState, result: Dict[str, Any]) -> None:
        """Log the end of agent execution."""
        decision = result.get("decision", "none")
        self.logger.info(
            f"Agent completed: {self.agent_name} -> {decision}",
            extra={
                "agent_name": self.agent_name,
                "decision": decision,
            },
        )


def record_thought(
    path_state: Dict[str, Any], step_name: str, text: str
) -> Dict[str, Any]:
    """Append a human-readable thought entry for *step_name* to the run's trace.

    ``path_state["thoughts_log"]`` accumulates one entry per node that has
    something genuine to say (LLM reasoning it already computed for its own
    purposes, or a data-driven summary of what it did). ``stream_agent_response``
    reads the tail of this list to attach a real "thinking" message to each
    step event, and concatenates the whole list into the final answer's
    ``thoughts`` attribute. No-op when *text* is empty so nodes that skip
    their LLM path (e.g. returning early) don't add a blank entry.
    """
    if not text:
        return path_state
    log = list(path_state.get("thoughts_log") or [])
    log.append({"node": step_name, "text": text})
    path_state["thoughts_log"] = log
    return path_state


class AgentExecutionError(Exception):
    """
    Custom exception for agent execution errors.

    Use this to distinguish agent errors from other exceptions.
    """

    pass


def agent_wrapper(agent: BaseAgent):
    """
    Wrapper function for agents that provides:
    - Input validation
    - Error handling
    - Logging
    - State management

    Usage in a pipeline:
        steps = {"step_name": agent_wrapper(MyAgent("my_agent"))}

    Args:
        agent: BaseAgent instance

    Returns:
        A function from state to the node's output
    """

    def wrapped(state: AgentState) -> Dict[str, Any]:
        """
        Wrapped agent execution function.

        The pipeline calls this for each agent node.
        It provides error handling and logging around the agent's execute method.
        """
        # Validate input
        if not agent.validate_input(state):
            message = f"Input validation failed for {agent.agent_name}"
            agent.logger.warning(message)
            path_state = agent.clean_failure_path_state(
                dict(state.get("path_state") or {})
            )
            path_state["error"] = {
                "type": "AgentInputValidationError",
                "message": message,
                "agent": agent.agent_name,
            }
            result: Dict[str, Any] = {"path_state": path_state}
            if agent.failure_decision is not None:
                result["decision"] = agent.failure_decision
                return result
            raise AgentExecutionError(message)

        # Log execution start
        agent.log_execution_start(state)

        try:
            # Execute agent
            result = agent.execute(state)

            # Ensure result is a dict
            if not isinstance(result, dict):
                raise AgentExecutionError(
                    f"Agent {agent.agent_name} returned non-dict result: {result}"
                )

            # Log execution end
            agent.log_execution_end(state, result)

            return result

        except AgentExecutionError as e:
            # Without a node-specific failure transition, returning path_state
            # would preserve the preceding node's decision and recreate the stale
            # routing failure this wrapper is meant to prevent.
            if agent.failure_decision is None:
                raise
            return agent.handle_error(e, state)
        except Exception as e:
            return agent.handle_error(e, state)

    # Preserve agent name for debugging
    wrapped.__name__ = f"{agent.agent_name}_wrapped"
    wrapped.__doc__ = f"Wrapped {agent.agent_name} agent execution"

    return wrapped
