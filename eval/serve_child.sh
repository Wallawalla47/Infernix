# Sourced by the evaluation wrappers (candidates RX-214). The server a run starts listens on a port of its own, and it
# counts as ready only while that child lives, its own log shows it listening on that port and /health answers there:
# a fixed port could be answered by another listener while the child had died or never bound it.

# Prints a port in [20000, 50000) that nothing answers on now. A listener taking it first only makes the child fail to
# bind and exit, which wait_server_ready reports.
pick_private_port() {
    local candidate pick
    for ((pick = 0; pick < 20; ++pick)); do
        candidate=$((20000 + RANDOM % 30000))
        if ! curl --silent --max-time 1 "http://127.0.0.1:${candidate}/health" >/dev/null 2>&1; then
            echo "${candidate}"
            return 0
        fi
    done
    echo "no free port found for the server" >&2
    return 1
}

# private_config CONFIG PORT OUT: CONFIG with its local endpoint (127.0.0.1:18080) pointed at PORT, written to OUT.
# A config that names no such endpoint, or still names port 18080 another way after the rewrite (localhost:18080),
# would send the evaluation somewhere other than this run's server: it is refused (DR-608).
private_config() {
    if ! grep -q "http://127\.0\.0\.1:18080" "$1"; then
        echo "evaluation config $1 names no http://127.0.0.1:18080 endpoint to point at the run's server" >&2
        return 1
    fi
    sed "s#http://127\.0\.0\.1:18080#http://127.0.0.1:$2#g" "$1" >"$3"
    if grep -q ":18080" "$3"; then
        echo "evaluation config $1 names port 18080 in a form other than http://127.0.0.1:18080" >&2
        return 1
    fi
}

# wait_server_ready PID LOG PORT SECONDS: returns once the child PID, whose output is LOG, listens on PORT and answers
# /health there; ends the script when the child exits first or SECONDS of elapsed time pass. The deadline is elapsed
# time, not a count of attempts (each probe and pause is cut to what remains of it: RX-653).
wait_server_ready() {
    local pid="$1" log="$2" port="$3" seconds="$4"
    local deadline=$((SECONDS + seconds)) left
    while :; do
        if ! kill -0 "${pid}" 2>/dev/null; then
            wait "${pid}" || true
            echo "infernix-serve exited before becoming ready; see ${log}" >&2
            exit 1
        fi
        left=$((deadline - SECONDS))
        if ((left <= 0)); then break; fi
        if grep -q "listening on http://127\.0\.0\.1:${port} " "${log}" 2>/dev/null &&
            curl --fail --silent --show-error --max-time "$((left < 2 ? left : 2))" \
                "http://127.0.0.1:${port}/health" >/dev/null 2>&1 &&
            kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
        left=$((deadline - SECONDS))
        if ((left <= 0)); then break; fi
        sleep 1
    done
    echo "infernix-serve did not become ready within ${seconds} seconds; see ${log}" >&2
    exit 1
}

# stop_server_child PID [GRACE]: asks the child to stop (SIGTERM), gives it GRACE seconds (default 60) to exit, then
# kills it, and reaps it either way: a child that ignores the request cannot hold the wrapper forever (DR-607).
stop_server_child() {
    local pid="$1" grace="${2:-60}" deadline
    if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
        return 0
    fi
    kill -TERM "${pid}" 2>/dev/null || true
    deadline=$((SECONDS + grace))
    while kill -0 "${pid}" 2>/dev/null && ((SECONDS < deadline)); do
        sleep 1
    done
    if kill -0 "${pid}" 2>/dev/null; then
        echo "infernix-serve (process ${pid}) did not stop within ${grace} s of SIGTERM: killing it" >&2
        kill -KILL "${pid}" 2>/dev/null || true
    fi
    wait "${pid}" 2>/dev/null || true
}
