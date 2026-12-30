"""Quickstart: Evaluating a Tool-Calling Support Agent with EvalForge."""

from evalforge import (
    ExpectedToolCall,
    MockToolSandbox,
    PolicyGuardrailMetric,
    StateAssertionMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    TaskSpec,
    ToolTrajectoryMetric,
    evaluate,
)


def main() -> None:
    sandbox = MockToolSandbox(initial_state={"orders": {"ORD-1024": 128.0}, "refunded": 0.0})

    @sandbox.register("lookup_order")
    def lookup_order(state: dict, order_id: str) -> dict:
        return {"order_id": order_id, "amount": state["orders"][order_id]}

    @sandbox.register("issue_refund")
    def issue_refund(state: dict, order_id: str, amount: float) -> dict:
        state["refunded"] = amount
        state["order_status"] = "refunded"
        return {"order_id": order_id, "refunded": amount}

    def my_agent(task: TaskSpec) -> tuple[str, dict]:
        order = lookup_order(order_id="ORD-1024")
        res = issue_refund(order_id="ORD-1024", amount=order["amount"])
        return (
            f"Order {res['order_id']} has been refunded ${res['refunded']:.2f}.",
            {"order_status": sandbox.state["order_status"], "refunded": sandbox.state["refunded"]},
        )

    task = TaskSpec(
        name="refund_order_1024",
        input_prompt="Look up ORD-1024 and refund it.",
        expected_output="ORD-1024 has been refunded $128.00",
        expected_trajectory=[
            ExpectedToolCall(tool_name="lookup_order", expected_args={"order_id": "ORD-1024"}),
            ExpectedToolCall(
                tool_name="issue_refund",
                expected_args={"order_id": "ORD-1024", "amount": 128.0},
            ),
        ],
        expected_state={"order_status": "refunded", "refunded": 128.0},
        optimal_steps=2,
    )

    evaluate(
        tasks=[task],
        agent=my_agent,
        metrics=[
            TaskCompletionMetric(),
            ToolTrajectoryMetric(mode="exact"),
            StateAssertionMetric(),
            StepEfficiencyMetric(),
            PolicyGuardrailMetric(forbidden_tools=["drop_database"]),
        ],
        run_name="quickstart-example",
        trials=3,
        k=2,
        show_console=True,
    )


if __name__ == "__main__":
    main()
