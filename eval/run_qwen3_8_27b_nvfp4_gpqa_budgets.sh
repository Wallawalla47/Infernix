#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=serve_child.sh
source "${repo_dir}/eval/serve_child.sh"
server_bin="${repo_dir}/build/apps/infernix-serve"
artifact="${repo_dir}/out/qwen3_8_27b_nvfp4.ninfer"
config="${repo_dir}/eval/configs/qwen3_8_27b_nvfp4_gpqa_budgets.yaml"
eval_python="${repo_dir}/eval/.venv/bin/python"
campaign_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
output_root="${repo_dir}/profiles/eval/qwen3_8_27b_nvfp4_gpqa_budgets_${campaign_stamp}"

for required_file in "${server_bin}" "${artifact}" "${config}" "${eval_python}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "missing required file: ${required_file}" >&2
        exit 1
    fi
done
if [[ ! -x "${server_bin}" || ! -x "${eval_python}" ]]; then
    echo "infernix-serve and the evaluation Python must be executable" >&2
    exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required for the server health check" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    tiers=(8k 16k 32k)
else
    tiers=("$@")
fi
# The whole tier list is checked before any output or server (DR-606), and a tier runs once: a repeat would reuse
# and overwrite its folder (DR-605).
declare -A seen_tier=()
for tier in "${tiers[@]}"; do
    case "${tier}" in
        8k | 16k | 32k) ;;
        *)
            echo "unknown tier: ${tier}; expected 8k, 16k, or 32k" >&2
            exit 2
            ;;
    esac
    if [[ -n "${seen_tier[${tier}]:-}" ]]; then
        echo "tier ${tier} is named twice; each tier runs once" >&2
        exit 2
    fi
    seen_tier[${tier}]=1
done

mkdir -p -- "${output_root}"
echo "campaign output: ${output_root}"

server_pid=""
cleanup_server() {
    # SIGTERM, a bounded grace, then SIGKILL and reap (DR-607): a stuck server cannot hold the wrapper.
    stop_server_child "${server_pid}"
    server_pid=""
}
trap cleanup_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_tier() {
    local tier="$1"
    local suite="$2"
    local budget="$3"
    local max_context="$4"
    local kv_capacity="$5"
    local concurrency="$6"
    local tier_dir="${output_root}/${tier}"
    local server_log="${tier_dir}/server.log"
    local request_log="${tier_dir}/server.requests.jsonl"
    local run_config="${tier_dir}/config.yaml"
    local port

    mkdir -p -- "${tier_dir}"
    port="$(pick_private_port)"
    private_config "${config}" "${port}" "${run_config}"
    echo "starting tier=${tier} budget=${budget} context=${max_context} kv=${kv_capacity} concurrency=${concurrency}"

    "${server_bin}" "${artifact}" \
        --host 127.0.0.1 \
        --port "${port}" \
        --model-id qwen3.8-27b \
        --max-context "${max_context}" \
        --kv-capacity "${kv_capacity}" \
        --max-concurrency "${concurrency}" \
        --max-pending-requests "${concurrency}" \
        --pending-timeout-ms 86400000 \
        --prefill-chunk 1024 \
        --kv-dtype int8 \
        --spec mtp \
        --draft-tokens 3 \
        --lm-head-draft \
        --default-thinking-budget "${budget}" \
        --request-log-jsonl "${request_log}" \
        >"${server_log}" 2>&1 &
    server_pid=$!

    wait_server_ready "${server_pid}" "${server_log}" "${port}" 180

    echo "running suite=${suite}; server_log=${server_log}; request_log=${request_log}"
    PYTHONPATH="${repo_dir}/eval" "${eval_python}" -m infernix_eval run \
        --config "${run_config}" \
        --suite "${suite}"

    cleanup_server
    echo "completed tier=${tier}"
}

for tier in "${tiers[@]}"; do
    case "${tier}" in
        8k)
            run_tier 8k gpqa_8k 8192 12352 auto 8
            ;;
        16k)
            run_tier 16k gpqa_16k 16384 20544 auto 8
            ;;
        32k)
            run_tier 32k gpqa_32k 32768 36928 211200 6
            ;;
        *)
            echo "unknown tier: ${tier}; expected 8k, 16k, or 32k" >&2
            exit 2
            ;;
    esac
done

echo "campaign completed: ${output_root}"
