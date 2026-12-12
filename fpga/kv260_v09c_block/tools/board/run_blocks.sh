#!/usr/bin/env bash
# Block-route byte-identity runner for the v09c board host.
#
# Required:
#   XCLBIN      board xclbin
#   HOST        board host binary (XRT build, not the mock)
#   BUNDLE_DIR  directory of MSRPBK1 bundles NAME.bin, each with its native
#               reference NAME.out (native_fixed_v09c NAME.bin NAME.out)
#   CLOCK_JSON  kria-clock --json-out file whose verdict is OK
# Optional:
#   RESULTS     output directory (default ${BUNDLE_DIR}/board)
#   MODES       "oneshot persistent" (default) or a subset
#
# One cell per bundle and launch mode: HOST_X0, warmups 0, reps 1. A cell
# passes when cmp_out.py reports MATCH for raw state, all 16 telemetry words
# and the selected route. Prints "BLOCK_IDENTITY cells=N failures=F" last and
# exits non-zero on any failure.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${XCLBIN:?set XCLBIN to the board xclbin}"
: "${HOST:?set HOST to the board host binary}"
: "${BUNDLE_DIR:?set BUNDLE_DIR to the bundle directory}"
: "${CLOCK_JSON:?set CLOCK_JSON to the kria-clock json-out file}"
RESULTS="${RESULTS:-${BUNDLE_DIR}/board}"
MODES="${MODES:-oneshot persistent}"
mkdir -p "${RESULTS}"

host_symbols="$(nm -C "${HOST}" 2>/dev/null || true)"
grep -q -i "xrt::" <<<"${host_symbols}" || { echo HOST_IS_MOCK; exit 1; }
python3 - "${CLOCK_JSON}" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
if doc.get("verdict") != "OK":
    sys.stderr.write("CLOCK_NOT_OK verdict=%s\n" % doc.get("verdict"))
    sys.exit(1)
PY

cells=0
fails=0
for bundle in "${BUNDLE_DIR}"/*.bin; do
    name="$(basename "${bundle}" .bin)"
    ref="${BUNDLE_DIR}/${name}.out"
    if [[ ! -f "${ref}" ]]; then
        echo "FAIL ${name}: no native reference"
        fails=$((fails + 1))
        continue
    fi
    for mode in ${MODES}; do
        flag="--one-shot"
        [[ "${mode}" == persistent ]] && flag="--persistent"
        out="${RESULTS}/${name}.${mode}.out"
        js="${RESULTS}/${name}.${mode}.json"
        cells=$((cells + 1))
        if ! "${HOST}" "${XCLBIN}" "${bundle}" "${out}" "${flag}" \
            --warmups 0 --reps 1 --start host_x0 --json-out "${js}" \
            >"${RESULTS}/${name}.${mode}.log" 2>&1; then
            echo "FAIL ${mode} ${name} (host exit)"
            fails=$((fails + 1))
            continue
        fi
        if ! grep -q '"backend":"xrt"' "${js}" || ! grep -q '"proj_mode":1' "${js}"; then
            echo "FAIL ${mode} ${name} (backend or proj_mode)"
            fails=$((fails + 1))
            continue
        fi
        if python3 "${script_dir}/cmp_out.py" "${ref}" "${out}" --json "${js}" \
            >"${RESULTS}/${name}.${mode}.cmp" 2>&1; then
            echo "MATCH ${mode} ${name}"
        else
            echo "FAIL ${mode} ${name} (compare: $(tail -1 "${RESULTS}/${name}.${mode}.cmp"))"
            fails=$((fails + 1))
        fi
    done
done
echo "BLOCK_IDENTITY cells=${cells} failures=${fails}"
[[ "${fails}" -eq 0 ]]
