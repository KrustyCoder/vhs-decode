#!/usr/bin/env bash
# Inside the locked base image, with both revisions extracted under $PWD.
set -euo pipefail
source candidate/tests/integration/cases.sh
for tree in reference candidate; do
    (cd "$tree" && python setup.py build_ext --inplace)
done

PYTHONPATH="$PWD/reference" python candidate/docker/check_stages.py

if (( $# == 0 )); then
    set -- "${BASIC_TESTS[@]}" "${MUTATION_TESTS[@]}"
fi
for name in "$@"; do
    input=${MUT_BASE[$name]:-$name}
    read -ra flags <<< "${FLAGS[$input]} ${MUT_FLAGS[$name]:-}"
    args=(--no_resample --threads 3 --system "${SYS[$input]}" --tf "${TF[$input]}" -f "${FREQ[$input]}" "${flags[@]}")
    for tree in reference candidate; do
        mkdir output
        python "$tree/vhs-decode" "${args[@]}" "/data/$input.flac" "output/$name"
        (
            cd output
            test -s "$name.tbc"
            test -s "$name.tbc.json"
            for file in *; do
                # Logs include wall clock timestamps and measured frame rates.
                [[ "$file" == "$name.log" ]] && continue
                test -s "$file"
                sha256sum -- "$file"
            done
        ) > "$tree.sha256"
        rm -r output
    done
    diff -u reference.sha256 candidate.sha256
    cat candidate.sha256
done
