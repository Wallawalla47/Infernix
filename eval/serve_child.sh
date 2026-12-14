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
private_config() {
    sed "s#http://127\.0\.0\.1:18080#http://127.0.0.1:$2#g" "$1" >"$3"
}

# wait_server_ready PID LOG PORT SECONDS: returns once the child PID, whose output is LOG, listens on PORT and answers
# /health there; ends the script when the child exits first or SECONDS pass.
wait_server_ready() {
    local pid="$1" log="$2" port="$3" seconds="$4" attempt
    for ((attempt = 1; attempt <= seconds; ++attempt)); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            wait "${pid}" || true
            echo "infernix-serve exited before becoming ready; see ${log}" >&2
            exit 1
        fi
        if grep -q "listening on http://127\.0\.0\.1:${port} " "${log}" 2>/dev/null &&
            curl --fail --silent --show-error --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 &&
            kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
        sleep 1
    done
    echo "infernix-serve did not become ready within ${seconds} seconds; see ${log}" >&2
    exit 1
}
