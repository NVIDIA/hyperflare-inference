#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
#
# Configure, verify, or tear down ConnectX-7 ASIC hardware hairpin (`skip_sw`
# `in_hw`) on one node of a switchless 4-node physical RoCEv2 ring (0-1-2-3-0)
# for `flare run --roce-ring`.
#
# Default mode is dry-run: commands are printed without modifying the host.
# Pass --apply to configure, --verify to inspect `in_hw` offload state, or
# --teardown to remove the hairpin rules and static routes.
#
# Ring wiring model (per rail, two rails per 4-Spark ring):
#   Rank r's clockwise port (CW_DEV) connects to rank (r+1)%4's counter-clockwise
#   port (CCW_DEV) on subnet 10.<link>.<rail>.0/30.
#
# Diagonal RoCEv2 traffic (0 <-> 2 and 1 <-> 3):
#   - Rail 0 uses the clockwise arc:     0 --CW--> 1 (hairpin CCW->CW) --CW--> 2
#                                        1 --CW--> 2 (hairpin CCW->CW) --CW--> 3
#   - Rail 1 uses the counter-clockwise: 0 --CCW-> 3 (hairpin CW->CCW) --CCW-> 2
#                                        1 --CCW-> 0 (hairpin CW->CCW) --CCW-> 3
#
# Example (rank 1 forwarding 0 <-> 2 on Rail 0, and sending to rank 3):
#   ./scripts/setup_cx7_hairpin_ring.sh \
#     --config /path/to/ring4.env --rank 1 [--lossless-qos] [--apply|--verify|--teardown]
#
# Config file format (sourced shell variables for ranks 0..3, rails 0..1):
#   # Netdev names on each rank r for clockwise (CW) and counter-clockwise (CCW) rails:
#   R0_CW0_DEV=enp1s0f0np0   R0_CW0_IP=10.1.0.1   R0_CW0_MAC=aa:bb:cc:dd:00:01
#   R0_CW1_DEV=enP2p1s0f0np0 R0_CW1_IP=10.1.1.1   R0_CW1_MAC=aa:bb:cc:dd:00:02
#   R0_CCW0_DEV=enp1s0f1np1  R0_CCW0_IP=10.4.0.2  R0_CCW0_MAC=aa:bb:cc:dd:00:03
#   R0_CCW1_DEV=enP2p1s0f1np1 R0_CCW1_IP=10.4.1.2 R0_CCW1_MAC=aa:bb:cc:dd:00:04
#   ... (same for R1_*, R2_*, R3_*)
#   # Optional: management IPs for `ib_write_lat` TCP control handshake hints:
#   R0_MGMT_IP=192.168.1.10 R1_MGMT_IP=192.168.1.11 R2_MGMT_IP=192.168.1.12 R3_MGMT_IP=192.168.1.13
#   # Optional: RDMA HCA names for `ib_write_lat` verification hints:
#   R0_CW0_HCA=rocep1s0f0 R0_CW1_HCA=roceP2p1s0f0 R0_CCW0_HCA=rocep1s0f1 R0_CCW1_HCA=roceP2p1s0f1
#   # Optional: RoCEv2 GID index (default 3 on DGX Spark), UDP port (default 4791),
#   # and TC 0 RX buffer size in bytes for --lossless-qos (default 1966080, within CX-7 2039 KiB max)
#   GID_INDEX=3
#   ROCE_UDP_PORT=4791
#   ROCE_RX_BUFFER_BYTES=1966080
#
# Options:
#   --lossless-qos  Configure DSCP trust + TC 0 PFC (`mlnx_qos --trust dscp --pfc 1,0,0,0,0,0,0,0`)
#                   and raise TC 0 RX buffer size on all 4 ring ports so untagged IPv4 RoCEv2
#                   (`traffic_class=0` / DSCP 0) throttles senders instead of overflowing
#                   intermediate receive queues (`rx_out_of_buffer`) during multi-MB 2:1 incast.
#
# Note: standard IPv4 (0x0800) UDP/4791 hardware hairpin requires `devlink dev
# eswitch` `mode switchdev` on transit ports. In `mode legacy`, ConnectX-7 RDMA
# RX steering intercepts UDP/4791 transit frames into `rx_icrc_encapsulated`
# before `tc` ingress sees them even when `tc` reports `in_hw`. `--apply` and
# `--verify` fail closed unless transit ports are in `mode switchdev`.

set -euo pipefail

MODE="dry-run"
CONFIG=""
RANK=""
LOSSLESS_QOS=0
PRIO_BASE=100

usage() {
    sed -n '2,57p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)       CONFIG="${2:?missing path}"; shift 2 ;;
        --rank)         RANK="${2:?missing rank}"; shift 2 ;;
        --lossless-qos) LOSSLESS_QOS=1; shift ;;
        --apply)        MODE="apply"; shift ;;
        --verify)       MODE="verify"; shift ;;
        --teardown)     MODE="teardown"; shift ;;
        --dry-run)      MODE="dry-run"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$CONFIG" || -z "$RANK" ]]; then
    echo "error: --config PATH and --rank 0..3 are required" >&2
    exit 2
fi
if [[ ! -f "$CONFIG" ]]; then
    echo "error: config file not found: $CONFIG" >&2
    exit 2
fi
if ! [[ "$RANK" =~ ^[0-3]$ ]]; then
    echo "error: --rank must be 0, 1, 2, or 3 (got '$RANK')" >&2
    exit 2
fi

# shellcheck disable=SC1090
source "$CONFIG"

GID_INDEX="${GID_INDEX:-3}"
ROCE_UDP_PORT="${ROCE_UDP_PORT:-4791}"
ROCE_RX_BUFFER_BYTES="${ROCE_RX_BUFFER_BYTES:-1966080}"

get_var() {
    local name="$1"
    if [[ -z "${!name:-}" ]]; then
        echo "error: missing required config variable: $name" >&2
        exit 2
    fi
    printf '%s' "${!name}"
}

run_cmd() {
    if [[ "$MODE" == "apply" || "$MODE" == "teardown" ]]; then
        echo "+ $*"
        "$@"
    else
        echo "[dry-run] $*"
    fi
}

CW_PEER=$(( (RANK + 1) % 4 ))
OPP_PEER=$(( (RANK + 2) % 4 ))
CCW_PEER=$(( (RANK + 3) % 4 ))

# Local interfaces on this rank
L_CW0_DEV=$(get_var "R${RANK}_CW0_DEV")
L_CW0_MAC=$(get_var "R${RANK}_CW0_MAC")
L_CW1_DEV=$(get_var "R${RANK}_CW1_DEV")
L_CW1_MAC=$(get_var "R${RANK}_CW1_MAC")
L_CCW0_DEV=$(get_var "R${RANK}_CCW0_DEV")
L_CCW0_MAC=$(get_var "R${RANK}_CCW0_MAC")
L_CCW1_DEV=$(get_var "R${RANK}_CCW1_DEV")
L_CCW1_MAC=$(get_var "R${RANK}_CCW1_MAC")

# Direct neighbor facing interfaces
CW_NEIGH_CCW0_MAC=$(get_var "R${CW_PEER}_CCW0_MAC")
CW_NEIGH_CCW1_MAC=$(get_var "R${CW_PEER}_CCW1_MAC")
CCW_NEIGH_CW0_MAC=$(get_var "R${CCW_PEER}_CW0_MAC")
CCW_NEIGH_CW1_MAC=$(get_var "R${CCW_PEER}_CW1_MAC")

# Opposite peer endpoints reached from this rank:
#   - Rail 0 (CW arc through CW_PEER):   local CW0  <-> opposite CCW0
#   - Rail 1 (CCW arc through CCW_PEER): local CCW1 <-> opposite CW1
# For RANK < OPP_PEER (0->2, 1->3):
#   Rail 0 = CW0 -> OPP CCW0 (via CW_PEER)
#   Rail 1 = CCW1 -> OPP CW1 (via CCW_PEER)
# For RANK > OPP_PEER (2->0, 3->1), the exact mirror uses the same physical arcs:
#   Rail 0 = CCW0 -> OPP CW0 (via CCW_PEER)
#   Rail 1 = CW1  -> OPP CCW1 (via CW_PEER)
if (( RANK < OPP_PEER )); then
    R0_LOC_DEV="$L_CW0_DEV"
    R0_NH_MAC="$CW_NEIGH_CCW0_MAC"
    R0_DST_IP=$(get_var "R${OPP_PEER}_CCW0_IP")

    R1_LOC_DEV="$L_CCW1_DEV"
    R1_NH_MAC="$CCW_NEIGH_CW1_MAC"
    R1_DST_IP=$(get_var "R${OPP_PEER}_CW1_IP")
else
    R0_LOC_DEV="$L_CCW0_DEV"
    R0_NH_MAC="$CCW_NEIGH_CW0_MAC"
    R0_DST_IP=$(get_var "R${OPP_PEER}_CW0_IP")

    R1_LOC_DEV="$L_CW1_DEV"
    R1_NH_MAC="$CW_NEIGH_CCW1_MAC"
    R1_DST_IP=$(get_var "R${OPP_PEER}_CCW1_IP")
fi

# Transit flows hairpinned BY this rank between CCW_PEER and CW_PEER:
#   1) CCW_PEER -> CW_PEER on Rail 0 (arrives on L_CCW0_DEV, exits L_CW0_DEV):
#      Destination IP is CW_PEER's CCW0 (when CCW_PEER < CW_PEER) or CW0 (reverse).
#      Actually both directions of a diagonal pair (CCW_PEER <-> CW_PEER) transit this rank!
#      - If CCW_PEER < CW_PEER (this rank is 1 handling 0<->2 on Rail 0, or rank 2 handling 1<->3 on Rail 0):
#        Forward  (CCW_PEER -> CW_PEER): in L_CCW0_DEV, dst_ip = CW_PEER_CCW0_IP -> out L_CW0_DEV (dst MAC CW_NEIGH_CCW0_MAC)
#        Reverse  (CW_PEER -> CCW_PEER): in L_CW0_DEV,  dst_ip = CCW_PEER_CW0_IP -> out L_CCW0_DEV (dst MAC CCW_NEIGH_CW0_MAC)
#      - If CCW_PEER > CW_PEER (this rank is 3 handling 2<->0 on Rail 1, or rank 0 handling 3<->1 on Rail 1):
#        Forward  (CW_PEER -> CCW_PEER): in L_CW1_DEV,  dst_ip = CCW_PEER_CW1_IP -> out L_CCW1_DEV (dst MAC CCW_NEIGH_CW1_MAC)
#        Reverse  (CCW_PEER -> CW_PEER): in L_CCW1_DEV, dst_ip = CW_PEER_CCW1_IP -> out L_CW1_DEV (dst MAC CW_NEIGH_CCW1_MAC)
if (( CCW_PEER < CW_PEER )); then
    TR_RAIL=0
    TR_CCW_DEV="$L_CCW0_DEV"
    TR_CCW_MAC="$L_CCW0_MAC"
    TR_CW_DEV="$L_CW0_DEV"
    TR_CW_MAC="$L_CW0_MAC"
    TR_CW_DST_IP=$(get_var "R${CW_PEER}_CCW0_IP")
    TR_CW_NH_MAC="$CW_NEIGH_CCW0_MAC"
    TR_CCW_DST_IP=$(get_var "R${CCW_PEER}_CW0_IP")
    TR_CCW_NH_MAC="$CCW_NEIGH_CW0_MAC"
else
    TR_RAIL=1
    TR_CCW_DEV="$L_CCW1_DEV"
    TR_CCW_MAC="$L_CCW1_MAC"
    TR_CW_DEV="$L_CW1_DEV"
    TR_CW_MAC="$L_CW1_MAC"
    TR_CW_DST_IP=$(get_var "R${CW_PEER}_CCW1_IP")
    TR_CW_NH_MAC="$CW_NEIGH_CCW1_MAC"
    TR_CCW_DST_IP=$(get_var "R${CCW_PEER}_CW1_IP")
    TR_CCW_NH_MAC="$CCW_NEIGH_CW1_MAC"
fi

check_switchdev_mode() {
    local dev="$1"
    if [[ "$MODE" == "dry-run" ]]; then
        echo "[dry-run] require 'mode switchdev' from devlink dev eswitch show pci/\$(basename \$(readlink -f /sys/class/net/${dev}/device))"
        return 0
    fi
    if [[ ! -e "/sys/class/net/${dev}/device" ]]; then
        echo "FAIL: netdev '${dev}' not found under /sys/class/net" >&2
        return 1
    fi
    local pci out
    pci=$(basename "$(readlink -f "/sys/class/net/${dev}/device")")
    out=$(devlink dev eswitch show "pci/${pci}" 2>&1) || {
        echo "FAIL: devlink dev eswitch show pci/${pci} (${dev}) failed: ${out}" >&2
        return 1
    }
    echo "$out"
    if ! grep -qw 'mode switchdev' <<<"$out"; then
        echo "FAIL: ${dev} (pci/${pci}) is not in 'mode switchdev' (got: ${out})." >&2
        echo "      In 'mode legacy', ConnectX-7 RDMA RX steering intercepts standard 0x0800 UDP/${ROCE_UDP_PORT}" >&2
        echo "      transit frames into rx_icrc_encapsulated before tc ingress sees them even when tc reports in_hw." >&2
        echo "      Switch transit ports to switchdev mode (devlink dev eswitch set pci/${pci} mode switchdev)" >&2
        echo "      or configure out-of-band Ethertype-tagged transit rules for legacy mode." >&2
        return 1
    fi
    return 0
}

verify_tc_rule() {
    local dev="$1"
    local expected_ip="$2"
    local out
    out=$(tc -s filter show dev "$dev" ingress pref "$PRIO_BASE" 2>&1) || {
        echo "FAIL: tc filter show failed on ${dev} pref ${PRIO_BASE}: ${out}" >&2
        return 1
    }
    echo "$out"
    if [[ -z "$out" ]]; then
        echo "FAIL: no tc ingress filter on ${dev} at pref ${PRIO_BASE}" >&2
        return 1
    fi
    if ! grep -q "dst_ip ${expected_ip}" <<<"$out"; then
        echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} missing dst_ip ${expected_ip}" >&2
        return 1
    fi
    if grep -qw 'not_in_hw' <<<"$out" || ! grep -qw 'in_hw' <<<"$out"; then
        echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} is not offloaded in_hw" >&2
        return 1
    fi
    return 0
}

apply_lossless_qos() {
    local dev="$1"
    # Flare QPs default to traffic_class=0 (untagged IPv4 DSCP 0 -> priority 0 / TC 0).
    # Switching trust mode from pcp to dscp enables hardware PFC on untagged RoCEv2,
    # and raising buffer 0 absorbs multi-MB 2:1 incast before xoff engages.
    run_cmd mlnx_qos -i "$dev" --trust dscp --pfc 1,0,0,0,0,0,0,0
    run_cmd mlnx_qos -i "$dev" --buffer_size "${ROCE_RX_BUFFER_BYTES},0,0,0,0,0,0,0"
}

verify_lossless_qos() {
    local dev="$1"
    if ! command -v mlnx_qos >/dev/null 2>&1; then
        echo "FAIL: mlnx_qos not found; cannot verify --lossless-qos on ${dev}" >&2
        return 1
    fi
    local out
    out=$(mlnx_qos -i "$dev" 2>&1) || {
        echo "FAIL: mlnx_qos -i ${dev} failed: ${out}" >&2
        return 1
    }
    if ! grep -qi 'trust state:[[:space:]]*dscp' <<<"$out"; then
        echo "FAIL: ${dev} QoS trust state is not dscp (untagged RoCEv2 will not trigger PFC)" >&2
        return 1
    fi
    if ! awk '/enabled/{flag=1; next} flag && $1 == "1" {ok=1; exit} flag{exit} END{exit !ok}' <<<"$out"; then
        echo "FAIL: ${dev} PFC is not enabled on TC 0" >&2
        return 1
    fi
    echo "OK: ${dev} trust=dscp, PFC TC 0 enabled"
    return 0
}

if [[ "$MODE" == "verify" ]]; then
    echo "=== Rank $RANK ConnectX-7 hairpin verification (transit rail $TR_RAIL: $CCW_PEER <-> $CW_PEER) ==="
    failures=0
    echo "--- devlink eswitch & tc ingress pref $PRIO_BASE ($TR_CCW_DEV -> dst $TR_CW_DST_IP) ---"
    check_switchdev_mode "$TR_CCW_DEV" || failures=$((failures + 1))
    verify_tc_rule "$TR_CCW_DEV" "$TR_CW_DST_IP" || failures=$((failures + 1))
    echo "--- devlink eswitch & tc ingress pref $PRIO_BASE ($TR_CW_DEV -> dst $TR_CCW_DST_IP) ---"
    check_switchdev_mode "$TR_CW_DEV" || failures=$((failures + 1))
    verify_tc_rule "$TR_CW_DEV" "$TR_CCW_DST_IP" || failures=$((failures + 1))
    echo "--- static routes & neighbors to opposite rank $OPP_PEER ---"
    ip route get "$R0_DST_IP" || failures=$((failures + 1))
    ip neigh show to "$R0_DST_IP" dev "$R0_LOC_DEV" || failures=$((failures + 1))
    ip route get "$R1_DST_IP" || failures=$((failures + 1))
    ip neigh show to "$R1_DST_IP" dev "$R1_LOC_DEV" || failures=$((failures + 1))
    if (( LOSSLESS_QOS == 1 )); then
        echo "--- lossless RoCEv2 QoS (DSCP trust + TC 0 PFC) ---"
        for dev in "$L_CW0_DEV" "$L_CW1_DEV" "$L_CCW0_DEV" "$L_CCW1_DEV"; do
            verify_lossless_qos "$dev" || failures=$((failures + 1))
        done
    fi
    opp_mgmt_var="R${OPP_PEER}_MGMT_IP"
    opp_mgmt_ip="${!opp_mgmt_var:-<rank_${OPP_PEER}_mgmt_ip>}"
    echo "--- 2-hop RDMA latency smoke test (server on rank $OPP_PEER, client on rank $RANK) ---"
    echo "  Use management IP (${opp_mgmt_ip}) for the TCP handshake; RDMA data rides the RoCE hairpin path:"
    echo "  Rail 0 target RoCE IP: $R0_DST_IP (egress dev $R0_LOC_DEV, GID index $GID_INDEX)"
    echo "  Rail 1 target RoCE IP: $R1_DST_IP (egress dev $R1_LOC_DEV, GID index $GID_INDEX)"
    echo "  Server (rank $OPP_PEER): ib_write_lat -d <opp_hca> -x $GID_INDEX -F --report_gbits"
    echo "  Client (rank $RANK):     ib_write_lat -d <local_hca> -x $GID_INDEX -F --report_gbits ${opp_mgmt_ip}"
    if (( failures > 0 )); then
        echo "VERIFICATION FAILED (${failures} check(s) failed)." >&2
        exit 1
    fi
    echo "VERIFICATION PASSED."
    exit 0
fi

if [[ "$MODE" == "teardown" ]]; then
    echo "=== Tearing down ConnectX-7 hairpin rules on rank $RANK ==="
    run_cmd tc filter del dev "$TR_CCW_DEV" ingress pref "$PRIO_BASE" || true
    run_cmd tc filter del dev "$TR_CW_DEV" ingress pref "$PRIO_BASE" || true
    run_cmd ip route del "${R0_DST_IP}/32" dev "$R0_LOC_DEV" || true
    run_cmd ip neigh del "$R0_DST_IP" dev "$R0_LOC_DEV" || true
    run_cmd ip route del "${R1_DST_IP}/32" dev "$R1_LOC_DEV" || true
    run_cmd ip neigh del "$R1_DST_IP" dev "$R1_LOC_DEV" || true
    exit 0
fi

echo "=== Configuring ConnectX-7 ASIC hairpin on rank $RANK (mode: $MODE) ==="
check_switchdev_mode "$TR_CCW_DEV"
check_switchdev_mode "$TR_CW_DEV"
if (( LOSSLESS_QOS == 1 )); then
    echo "# Lossless RoCEv2 QoS (DSCP trust + TC 0 PFC + ${ROCE_RX_BUFFER_BYTES} B RX buffer):"
    for dev in "$L_CW0_DEV" "$L_CW1_DEV" "$L_CCW0_DEV" "$L_CCW1_DEV"; do
        apply_lossless_qos "$dev"
    done
fi
echo "# Endpoint routes to opposite rank $OPP_PEER:"
echo "#   Rail 0: $R0_LOC_DEV -> $R0_DST_IP (next-hop MAC $R0_NH_MAC)"
echo "#   Rail 1: $R1_LOC_DEV -> $R1_DST_IP (next-hop MAC $R1_NH_MAC)"
run_cmd ip route replace "${R0_DST_IP}/32" dev "$R0_LOC_DEV"
run_cmd ip neigh replace "$R0_DST_IP" lladdr "$R0_NH_MAC" dev "$R0_LOC_DEV" nud permanent
run_cmd ip route replace "${R1_DST_IP}/32" dev "$R1_LOC_DEV"
run_cmd ip neigh replace "$R1_DST_IP" lladdr "$R1_NH_MAC" dev "$R1_LOC_DEV" nud permanent

echo "# Hardware-offloaded (skip_sw) transit hairpin on rail $TR_RAIL ($CCW_PEER <-> $CW_PEER):"
run_cmd tc qdisc replace dev "$TR_CCW_DEV" clsact
run_cmd tc qdisc replace dev "$TR_CW_DEV" clsact

# Transit CCW -> CW (e.g. rank 0 -> rank 2 via rank 1)
run_cmd tc filter replace dev "$TR_CCW_DEV" ingress protocol ip pref "$PRIO_BASE" handle 1 \
    flower skip_sw ip_proto udp dst_port "$ROCE_UDP_PORT" dst_ip "${TR_CW_DST_IP}/32" \
    action pedit ex \
        munge eth dst set "$TR_CW_NH_MAC" \
        munge eth src set "$TR_CW_MAC" \
    pipe action mirred egress redirect dev "$TR_CW_DEV"

# Transit CW -> CCW (e.g. rank 2 -> rank 0 via rank 1)
run_cmd tc filter replace dev "$TR_CW_DEV" ingress protocol ip pref "$PRIO_BASE" handle 1 \
    flower skip_sw ip_proto udp dst_port "$ROCE_UDP_PORT" dst_ip "${TR_CCW_DST_IP}/32" \
    action pedit ex \
        munge eth dst set "$TR_CCW_NH_MAC" \
        munge eth src set "$TR_CCW_MAC" \
    pipe action mirred egress redirect dev "$TR_CCW_DEV"

if [[ "$MODE" == "apply" ]]; then
    echo "Applied. Run with --verify to confirm 'in_hw' offload on $TR_CCW_DEV and $TR_CW_DEV."
fi
