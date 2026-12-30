#!/usr/bin/env bash
# Inside the locked base image, with both revisions extracted under $PWD.
set -euo pipefail
if [[ ${1:-} == --unit ]]; then
    cd candidate
    python setup.py build_ext --inplace
    mkdir -p tests/data
    ln -s /data/* tests/data/
    exec python -m pytest -q -rs tests
fi

source candidate/tests/integration/cases.sh
for tree in reference candidate; do
    (cd "$tree" && python setup.py build_ext --inplace) >&2
done

PYTHONPATH="$PWD/reference" python candidate/docker/check_stages.py >&2

decode() {
    local tree=$1 name=$2
    if [[ $name == hifi_pal ]]; then
        python "$tree/hifi-decode" --pal -f 10 --threads 1 --overwrite \
            reference/tests/hifi_fixtures/VHS_PAL_HiFi_FM_RF_8-bit_10msps_5sec.flac "output/$name.flac"
        test -s "output/$name.flac"
    else
        local input=${MUT_BASE[$name]:-$name}
        local -a flags
        local -a gpu=()
        if [[ $tree == candidate && ${VHS_BUILD_VULKAN:-0} == 1 ]]; then
            case ${VHS_VULKAN_RF:-0} in
                0) gpu+=(--vulkan-verify) ;;
                1) gpu+=(--vulkan-rf) ;;
                verify) gpu+=(--vulkan-rf --vulkan-verify) ;;
                fast) gpu+=(--vulkan-rf-fast) ;;
                *) echo "Invalid VHS_VULKAN_RF setting" >&2; exit 1 ;;
            esac
            if [[ -n ${VHS_VULKAN_DEVICE:-} ]]; then
                gpu+=(--vulkan-device "$VHS_VULKAN_DEVICE")
            fi
        fi
        read -ra flags <<< "${FLAGS[$input]} ${MUT_FLAGS[$name]:-}"
        python "$tree/vhs-decode" "${gpu[@]}" --no_resample --threads 3 --system "${SYS[$input]}" \
            --tf "${TF[$input]}" -f "${FREQ[$input]}" "${flags[@]}" "/data/$input.flac" "output/$name"
        test -s "output/$name.tbc"
        test -s "output/$name.tbc.json"
    fi
}

if (( $# == 0 )); then
    set -- "${BASIC_TESTS[@]}" "${MUTATION_TESTS[@]}" hifi_pal
fi
for name in "$@"; do
    if [[ $name != hifi_pal && ! -v SYS[$name] && ! -v MUT_BASE[$name] ]]; then
        echo "Unknown parity case: $name" >&2
        exit 1
    fi
    for tree in reference candidate; do
        echo "Decoding $name with $tree" >&2
        mkdir output
        decode "$tree" "$name" >&2
        (
            cd output
            for file in *; do
                # Logs include wall clock timestamps and measured frame rates.
                [[ "$file" == "$name.log" ]] && continue
                test -s "$file"
                sha256sum -- "$file"
            done
        ) > "$tree.sha256"
        rm -r output
    done
    diff -u reference.sha256 candidate.sha256 >&2
    cat candidate.sha256
done
