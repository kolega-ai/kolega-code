"""Eval cell output accumulation: streamed frames must join in arrival order."""

from kolega_code.agent.eval.kernel import EvalCellResult, _Execution
from kolega_code.agent.eval.protocol import FRAME_STDERR, FRAME_STDOUT


def test_execution_joins_streamed_stdout_in_order():
    execution = _Execution(1, "run")
    for text in ("one\n", "two\n", "three\n"):
        execution.handle_frame({"type": FRAME_STDOUT, "data": text})

    execution.finish_output()

    assert execution.result.stdout == "one\ntwo\nthree\n"
    assert execution.result.stderr == ""


def test_execution_joins_streamed_stderr_in_order():
    execution = _Execution(1, "run")
    execution.handle_frame({"type": FRAME_STDERR, "data": "first\n"})
    execution.handle_frame({"type": FRAME_STDERR, "data": "second\n"})

    execution.finish_output()

    assert execution.result.stderr == "first\nsecond\n"
    assert execution.result.stdout == ""


def test_execution_routes_stream_frames_to_matching_accumulator():
    execution = _Execution(1, "run")

    execution.handle_frame({"type": FRAME_STDOUT, "data": "a"})
    execution.handle_frame({"type": FRAME_STDERR, "data": "b"})
    execution.handle_frame({"type": FRAME_STDOUT, "data": "c"})
    execution.finish_output()

    assert execution.result.stdout == "ac"
    assert execution.result.stderr == "b"


def test_result_constructor_preserves_output():
    result = EvalCellResult(stdout="hello\n", stderr="oops\n")

    assert result.stdout == "hello\n"
    assert result.stderr == "oops\n"
