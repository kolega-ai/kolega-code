#!/usr/bin/env bash

set -eo pipefail

echo "Running kolega-code tests..."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_SLOW=false
RUN_COVERAGE=false
COVERAGE_FAIL_UNDER=45
PYTEST_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --all|--slow)
      RUN_SLOW=true
      ;;
    --coverage)
      RUN_COVERAGE=true
      ;;
    --coverage-fail-under=*)
      RUN_COVERAGE=true
      COVERAGE_FAIL_UNDER="${arg#*=}"
      ;;
    *)
      PYTEST_ARGS+=("$arg")
      ;;
  esac
done

if [ -n "${PYTEST_WORKERS:-}" ]; then
  NUM_CPUS="$PYTEST_WORKERS"
elif command -v nproc &> /dev/null; then
  NUM_CPUS=$(nproc)
elif command -v sysctl &> /dev/null; then
  NUM_CPUS=$(sysctl -n hw.ncpu 2>/dev/null || echo auto)
else
  NUM_CPUS=auto
fi

echo "Running tests with ${NUM_CPUS} parallel workers"

# The default load scheduler hands each worker a large contiguous chunk of the
# test list; on the suite's uneven durations one worker can finish early while
# the other still owns a long tail. Work stealing lets an idle worker take
# queued tests from a busy one. An explicit --dist later on the command line wins.
PYTEST_BASE_ARGS=(-ra --durations=50 --import-mode=importlib -n "$NUM_CPUS" --dist=worksteal)

if [ "$RUN_COVERAGE" = true ]; then
  # coverage.py's sysmon core (Python 3.12+) records the same lines as the C
  # tracer with almost no runtime overhead. An explicit COVERAGE_CORE wins.
  if [ -z "${COVERAGE_CORE:-}" ] && uv run python -c 'import sys; raise SystemExit(sys.version_info < (3, 12))'; then
    export COVERAGE_CORE=sysmon
  fi
  PYTEST_BASE_ARGS+=(--cov=kolega_code --cov-report=term-missing --cov-report=xml --cov-fail-under="$COVERAGE_FAIL_UNDER")
fi

if [ "$RUN_SLOW" = true ]; then
  echo "Running all tests, including slow and integration tests..."
  uv run pytest "${PYTEST_BASE_ARGS[@]}" "${PYTEST_ARGS[@]}"
else
  echo "Running fast tests only. Use './run_tests.sh --all' to include slow and integration tests."
  uv run pytest "${PYTEST_BASE_ARGS[@]}" -m "not slow" "${PYTEST_ARGS[@]}"
fi

echo "All tests completed."
