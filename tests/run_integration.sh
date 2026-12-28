#!/bin/bash
set -euo pipefail

# Enable hash regeneration with:
#   REGENERATE_HASHES=1 ./script.sh
# or:
#   ./script.sh --regenerate-hashes
REGENERATE_HASHES="${REGENERATE_HASHES:-0}"

if [[ "${1:-}" == "--regenerate-hashes" ]]; then
    REGENERATE_HASHES=1
    shift
fi

# Global flags applied to every vhs-decode invocation.
GLOBAL_FLAGS=(--no_resample --threads 3)

TEST_ROOT="${GITHUB_WORKSPACE:-$(pwd)}/tests"
TEST_DATA_INPUT="$TEST_ROOT/data"
TEST_DATA_OUTPUT=$(mktemp -d)

EXPECTED_HASHES="$TEST_ROOT/integration/hashes"
CALC_HASH="$TEST_ROOT/integration/calc_hash.sh"
CHECK_HASH="$TEST_ROOT/integration/check_hash.sh"

pass_count=0
passes=""
fail_count=0
failures=""

hash_pass_count=0
hash_passes=""
hash_fail_count=0
hash_failures=""

source "$TEST_ROOT/integration/cases.sh"

# ── Execution engine ─────────────────────────────────────────────────────────

# Build and run a vhs-decode command.
#   run_decode <input_basename> <output_basename> [extra_flags...]
#
# Flag order mirrors the originals:
#   --system  [--tf]  [per-input flags]  -f  [global]  [mutation flags]  input.flac  output
run_decode() {
    local test_name="$1" input_name="$2" output_name="$3"
    shift 3

    local -a cmd=(vhs-decode "${GLOBAL_FLAGS[@]}" --system "${SYS[$input_name]}" --tf "${TF[$input_name]}" -f "${FREQ[$input_name]}")

    if [[ -n "${FLAGS[$input_name]}" ]]; then
        local -a input_flags
        read -ra input_flags <<< "${FLAGS[$input_name]}"
        cmd+=("${input_flags[@]}")
    fi

    if [[ $# -gt 0 ]]; then
        cmd+=("$@")
    fi

    cmd+=("$TEST_DATA_INPUT/${input_name}.flac" "$TEST_DATA_OUTPUT/$output_name")

    echo "${cmd[*]}"
    if "${cmd[@]}"; then
        (( ++pass_count ))
        passes+="${test_name}"$'\n'
    else
        echo "FAILED: ${test_name}" >&2
        (( ++fail_count ))
        failures+="${test_name}"$'\n'
    fi
}

assert_decode_output() {
    local test_name="$1" input_name="$2" result=0

    if (( REGENERATE_HASHES )); then
        echo "Regenerating hashes for: $input_name"
        "$CALC_HASH" "$input_name" "$TEST_DATA_OUTPUT" "$EXPECTED_HASHES"
    fi

    $CHECK_HASH "$input_name" "$TEST_DATA_OUTPUT" "$EXPECTED_HASHES" || result=$?

    if (( result == 0)); then
        (( ++hash_pass_count ))
        hash_passes+="${test_name}"$'\n'
    else
        echo "FAILED: ${test_name}" >&2
        (( ++hash_fail_count ))
        hash_failures+="${test_name}"$'\n'
    fi
}

# ── Run ──────────────────────────────────────────────────────────────────────

echo "=== Basic tests ==="
echo ""

for _name in "${BASIC_TESTS[@]}"; do
    TEST_NAME="Basic Test, $_name"

    echo "::group::$TEST_NAME"
    run_decode "$TEST_NAME" "$_name" "$_name"
    # TODO: Figure out a way to deterministically compare the TBC files
    #       Decodes are slightly different depending on the python version / system architecture
    # assert_decode_output "$TEST_NAME" "$_name" "$_name"
    echo "::endgroup::"
done

echo ""
echo "=== Mutation tests ==="
echo ""

for _name in "${MUTATION_TESTS[@]}"; do
    read -ra _extra <<< "${MUT_FLAGS[$_name]}"

    TEST_NAME="Mutation Test, $_name ${MUT_BASE[$_name]}"

    echo "::group::$TEST_NAME"
    run_decode "$TEST_NAME" "${MUT_BASE[$_name]}" "$_name" "${_extra[@]}"
    # TODO: Figure out a way to deterministically compare the TBC files
    #       Decodes are slightly different depending on the python version / system architecture
    echo "::endgroup::"
done

# ── Summary ──────────────────────────────────────────────────────────────────

total=$(( pass_count + fail_count ))
echo ""
echo "=== Results: ${pass_count}/${total} passed, ${fail_count} failed ==="

echo ""
echo "=== Passed Decode ==="
echo "${passes:-None}"

echo ""
echo "=== Passed Hash ==="
echo "${hash_passes:-None}"

echo ""
echo "=== Failed Decode ==="
echo "${failures:-None}"

echo ""
echo "=== Failed Hash ==="
echo "${hash_failures:-None}"

exit $(( fail_count > 0 ? 1 : 0 ))
