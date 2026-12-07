#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
#
# Configure, verify, or tear down ConnectX-7 ASIC hardware hairpin (`skip_sw`
# `in_hw`) on one node of a switchless 4-node physical RoCEv2 ring (0-1-2-3-0)
# for `flare run --roce-ring`.
#
# Default mode is dry-run: commands are printed without modifying the host.
# Pass --apply to configure, --verify to inspect `in_hw` offload, routes, and
# permanent neighbors, or --teardown to remove the hairpin rules and routes.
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
#     --config /path/to/ring4.env --rank 1 [--transit-ethertype 0x88b5] \
#     [--state-file /run/flare-cx7-hairpin-rank1.state] \
#     [--apply|--verify|--teardown]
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
#   # Optional: RoCEv2 GID index (default 3), UDP port (default 4791), tc pref (default 100),
#   # and optional non-0x0800 transit Ethertype (e.g. 0x88b5) for mode legacy RX bypass:
#   GID_INDEX=3
#   ROCE_UDP_PORT=4791
#   PRIO_BASE=100
#   TRANSIT_ETHERTYPE=
#
# Notes for dual-PF ConnectX-7 (`mode legacy`, factory IEEE 802.3x Global Pause):
#   - Do not switch dual-PF ConnectX-7 ports to `mode switchdev`: cross-PF
#     `tc flower skip_sw ... mirred` fails (`devices are not the same uplink`)
#     and RDMA shifts off port 1.
#   - IMPORTANT (`mode legacy` RDMA RX steering): ConnectX-7 in `mode legacy`
#     intercepts standard IPv4 (`0x0800`) UDP/4791 transit frames into
#     `rx_icrc_encapsulated` before `tc` ingress sees them even when `tc`
#     reports `in_hw`. This script alone does NOT install the sending host's
#     out-of-band TX Ethertype tagger (e.g. `mlx5dv_dr` RDMA TX steering).
#     The TX tagger must rewrite multi-hop transit destination frames only
#     (1-hop direct peers share the same QPs and have no destination untag
#     rule, so 1-hop frames must remain `0x0800`). When using an external TX
#     tagger, pass `--transit-ethertype 0x88b5` (or `0x88b8`) so this script
#     matches the tagged Ethertype on transit ingress and restores `0x0800`
#     before `mirred egress redirect`.
#   - `--apply` checks ownership of chain 0 `pref $PRIO_BASE` handle 1 plus the
#     opposite-rank host routes and permanent neighbors before modifying host
#     state, deletes only its own chain 0 `flower` handle 1 (`chain 0` +
#     `protocol` + `pref` + `handle 1`) so `mlx5e_hairpin_entry` `refcnt` drops
#     to 0 and allocates a fresh RQ->SQ pair cleanly after link or port bounces,
#     and preserves any other handles, chains, or pre-existing routes/neighbors.
#     Conflicting occupants are rejected before any host mutation.
#   - No PFC or DSCP QoS changes are required: Flare's native RoCE proxy paces
#     multi-hop pipelined/varlen writes to 128 KiB in-flight per (HCA, peer),
#     keeping intermediate hairpin RQ occupancy below ConnectX-7's 512 KiB SRAM.

set -euo pipefail

MODE=""
CONFIG=""
RANK=""
PRIO_BASE=""
TRANSIT_ETHERTYPE_CLI=""
STATE_FILE_CLI=""

usage() {
    awk 'NR == 1 { next } /^set -euo pipefail/ { exit } { sub(/^# ?/, ""); print }' "$0"
}

set_mode() {
    if [[ -n "$MODE" && "$MODE" != "$1" ]]; then
        echo "error: mutually exclusive mode flags (--$MODE and --$1)" >&2
        exit 2
    fi
    MODE="$1"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)            CONFIG="${2:?missing path}"; shift 2 ;;
        --rank)              RANK="${2:?missing rank}"; shift 2 ;;
        --transit-ethertype) TRANSIT_ETHERTYPE_CLI="${2:?missing hex ethertype}"; shift 2 ;;
        --state-file)        STATE_FILE_CLI="${2:?missing state file path}"; shift 2 ;;
        --apply)             set_mode "apply"; shift ;;
        --verify)            set_mode "verify"; shift ;;
        --teardown)          set_mode "teardown"; shift ;;
        --dry-run)           set_mode "dry-run"; shift ;;
        -h|--help)           usage; exit 0 ;;
        *)                   echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
MODE="${MODE:-dry-run}"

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
PRIO_BASE="${PRIO_BASE:-100}"
TRANSIT_ETHERTYPE="${TRANSIT_ETHERTYPE_CLI:-${TRANSIT_ETHERTYPE:-}}"
STATE_FILE="${STATE_FILE_CLI:-${STATE_FILE:-/run/flare-cx7-hairpin-rank${RANK}.state}}"

if [[ -n "$TRANSIT_ETHERTYPE" ]]; then
    if ! [[ "$TRANSIT_ETHERTYPE" =~ ^0x[0-9a-fA-F]{4}$ ]] || [[ "${TRANSIT_ETHERTYPE,,}" == "0x0800" ]]; then
        echo "error: --transit-ethertype must be a non-0x0800 16-bit hex Ethertype (e.g. 0x88b5), got '$TRANSIT_ETHERTYPE'" >&2
        exit 2
    fi
    TC_PROTO="${TRANSIT_ETHERTYPE,,}"
    TC_PROTO_HEX="${TC_PROTO#0x}"
    TC_PROTO_DEC="$((16#${TC_PROTO_HEX}))"
else
    TC_PROTO="ip"
    TC_PROTO_HEX=""
    TC_PROTO_DEC=""
fi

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

# Transit flows hairpinned BY this rank between CCW_PEER and CW_PEER.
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

warn_plain_ethertype() {
    if [[ -z "$TRANSIT_ETHERTYPE" ]]; then
        echo "NOTE: plain protocol ip (0x0800) selected without --transit-ethertype."
        echo "      On dual-PF ConnectX-7 in mode legacy, RDMA RX steering intercepts 0x0800"
        echo "      UDP/4791 into rx_icrc_encapsulated unless an external sending-host TX"
        echo "      Ethertype tagger (tagging multi-hop transit destinations only) is paired"
        echo "      with --transit-ethertype."
    fi
}

install_hairpin_rule() {
    local in_dev="$1"
    local in_mac="$2"
    local dst_ip="$3"
    local out_dev="$4"
    local nh_mac="$5"
    local out_mac="$6"
    if [[ -n "$TRANSIT_ETHERTYPE" ]]; then
        run_cmd tc filter replace dev "$in_dev" ingress chain 0 protocol "$TC_PROTO" pref "$PRIO_BASE" handle 1 \
            flower skip_sw dst_mac "$in_mac" \
            action pedit ex \
                munge eth type set 0x0800 \
                munge eth dst set "$nh_mac" \
                munge eth src set "$out_mac" \
            pipe action mirred egress redirect dev "$out_dev"
    else
        run_cmd tc filter replace dev "$in_dev" ingress chain 0 protocol "$TC_PROTO" pref "$PRIO_BASE" handle 1 \
            flower skip_sw ip_proto udp dst_port "$ROCE_UDP_PORT" dst_ip "${dst_ip}/32" \
            action pedit ex \
                munge eth dst set "$nh_mac" \
                munge eth src set "$out_mac" \
            pipe action mirred egress redirect dev "$out_dev"
    fi
}

escape_ere() {
    printf '%s' "$1" | sed 's/[][\\.^$*+?(){}|]/\\&/g'
}

tc_header_matches_classifier() {
    local header="$1"
    if ! grep -qiE '[[:space:]]chain[[:space:]]+0([[:space:]]|$)' <<<"$header"; then
        return 1
    fi
    if ! grep -qiE '[[:space:]]flower([[:space:]]|$)' <<<"$header"; then
        return 1
    fi
    if [[ -n "$TRANSIT_ETHERTYPE" ]]; then
        grep -qiE "[[:space:]]protocol[[:space:]]+((0x)?${TC_PROTO_HEX}|\[${TC_PROTO_DEC}\])([[:space:]]|$)" <<<"$header"
    else
        grep -qiE '[[:space:]]protocol[[:space:]]+(ip|0x0?800|\[2048\])([[:space:]]|$)' <<<"$header"
    fi
}

# Extract the unique chain 0 handle 0x1 filter stanza from `tc filter show` output.
# Exits non-zero if more than one matching stanza appears.
extract_handle1_stanza() {
    awk '
        /^filter[[:space:]]/ {
            is_match = ($0 ~ /[[:space:]]chain[[:space:]]+0([[:space:]]|$)/ \
                        && $0 ~ /[[:space:]]handle[[:space:]]+(0[xX]0*1|1)([[:space:]]|$)/)
            if (is_match) {
                matches++
            }
            in_target = is_match
        }
        in_target { print }
        END {
            if (matches > 1) {
                exit 3
            }
        }
    '
}

# Validate one handle 0x1 stanza against the expected hairpin match and actions.
# When require_in_hw=1 (--verify), also require hardware offload (`in_hw` without `not_in_hw`).
check_tc_rule_stanza() {
    local dev="$1"
    local stanza="$2"
    local expected_in_mac="$3"
    local expected_ip="$4"
    local out_dev="$5"
    local expected_dst_mac="$6"
    local expected_src_mac="$7"
    local require_in_hw="$8"
    local emit_errors="$9"
    local header in_mac_re dst_ip_re out_dev_re dst_hex src_hex dst_w0 dst_w1 src_w0 src_w1

    header=$(head -n 1 <<<"$stanza")
    if ! tc_header_matches_classifier "$header"; then
        (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 has unexpected protocol or classifier: ${header}" >&2
        return 1
    fi
    if ! grep -qw 'skip_sw' <<<"$stanza"; then
        (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 missing skip_sw" >&2
        return 1
    fi
    if (( require_in_hw )); then
        if grep -qw 'not_in_hw' <<<"$stanza" || ! grep -qw 'in_hw' <<<"$stanza"; then
            (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 is not offloaded in_hw" >&2
            return 1
        fi
    fi
    if [[ -n "$TRANSIT_ETHERTYPE" ]]; then
        in_mac_re=$(escape_ere "$expected_in_mac")
        if ! grep -qiE "(^|[[:space:]])eth_type[[:space:]]+(0x)?${TC_PROTO_HEX}([[:space:]]|$)" <<<"$stanza"; then
            (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 missing eth_type ${TRANSIT_ETHERTYPE}" >&2
            return 1
        fi
        if ! grep -qiE "(^|[[:space:]])dst_mac[[:space:]]+${in_mac_re}([[:space:]]|$)" <<<"$stanza"; then
            (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 missing dst_mac ${expected_in_mac}" >&2
            return 1
        fi
        if ! grep -qiE 'at eth\+12:[[:space:]]*val 08000000 mask 0000ffff' <<<"$stanza"; then
            (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 missing pedit eth type restore to 0x0800 (at eth+12)" >&2
            return 1
        fi
    else
        dst_ip_re=$(escape_ere "$expected_ip")
        if ! grep -qiE '(^|[[:space:]])ip_proto[[:space:]]+udp([[:space:]]|$)' <<<"$stanza" \
            || ! grep -qiE "(^|[[:space:]])dst_port[[:space:]]+${ROCE_UDP_PORT}([[:space:]]|$)" <<<"$stanza" \
            || ! grep -qiE "(^|[[:space:]])dst_ip[[:space:]]+${dst_ip_re}(/32)?([[:space:]]|$)" <<<"$stanza"; then
            (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 missing udp/${ROCE_UDP_PORT} dst_ip ${expected_ip}/32" >&2
            return 1
        fi
    fi
    out_dev_re=$(escape_ere "$out_dev")
    if ! grep -qiE "Egress Redirect to device ${out_dev_re}\)" <<<"$stanza"; then
        (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 missing mirred Egress Redirect to device ${out_dev}" >&2
        return 1
    fi
    # Standard iproute2 renders `pedit ex munge eth dst/src set <mac>` as raw
    # 32-bit offset/val/mask keys at eth+0, eth+4, and eth+8.
    dst_hex="${expected_dst_mac//:/}"
    dst_hex="${dst_hex,,}"
    src_hex="${expected_src_mac//:/}"
    src_hex="${src_hex,,}"
    dst_w0="${dst_hex:0:8}"
    dst_w1="${dst_hex:8:4}0000"
    src_w0="0000${src_hex:0:4}"
    src_w1="${src_hex:4:8}"
    if ! grep -qiE "at eth\+0:[[:space:]]*val ${dst_w0} mask 00000000" <<<"$stanza" \
        || ! grep -qiE "at eth\+4:[[:space:]]*val ${dst_w1} mask 0000ffff" <<<"$stanza" \
        || ! grep -qiE "at eth\+4:[[:space:]]*val ${src_w0} mask ffff0000" <<<"$stanza" \
        || ! grep -qiE "at eth\+8:[[:space:]]*val ${src_w1} mask 00000000" <<<"$stanza"; then
        (( emit_errors )) && echo "FAIL: tc ingress filter on ${dev} pref ${PRIO_BASE} handle 0x1 missing pedit eth dst/src MAC rewrites (${expected_dst_mac}, ${expected_src_mac})" >&2
        return 1
    fi
    return 0
}

# Preflight ownership check before mutating host state on --apply or --teardown.
# Prints "absent" when chain 0 handle 0x1 is free (preserving any other flower
# handles at pref $PRIO_BASE and any other chains), prints "owned" when chain 0
# handle 0x1 is this helper's rule, and fails non-zero when a foreign classifier
# or conflicting chain 0 handle 0x1 occupies pref $PRIO_BASE.
inspect_hairpin_slot() {
    local dev="$1"
    local expected_in_mac="$2"
    local expected_ip="$3"
    local out_dev="$4"
    local expected_dst_mac="$5"
    local expected_src_mac="$6"
    local out header stanza

    out=$(tc filter show dev "$dev" ingress chain 0 pref "$PRIO_BASE" 2>&1) || {
        echo "FAIL: tc filter show failed on ${dev} chain 0 pref ${PRIO_BASE}: ${out}" >&2
        return 1
    }
    if [[ -z "$out" ]]; then
        printf 'absent'
        return 0
    fi
    while IFS= read -r header; do
        [[ "$header" =~ ^filter[[:space:]] ]] || continue
        if ! tc_header_matches_classifier "$header"; then
            echo "FAIL: conflicting tc ingress classifier on ${dev} at chain 0 pref ${PRIO_BASE} (expected protocol ${TC_PROTO} flower chain 0): ${header}" >&2
            return 1
        fi
    done <<<"$out"

    if ! stanza=$(extract_handle1_stanza <<<"$out"); then
        echo "FAIL: multiple tc ingress chain 0 handle 0x1 filters found on ${dev} pref ${PRIO_BASE}; refusing to modify or delete" >&2
        return 1
    fi
    if [[ -z "$stanza" ]]; then
        printf 'absent'
        return 0
    fi
    if check_tc_rule_stanza "$dev" "$stanza" "$expected_in_mac" "$expected_ip" "$out_dev" "$expected_dst_mac" "$expected_src_mac" 0 0; then
        printf 'owned'
        return 0
    fi
    echo "FAIL: conflicting tc ingress filter already occupies ${dev} chain 0 pref ${PRIO_BASE} handle 0x1; refusing to modify or delete it (choose an unused PRIO_BASE)" >&2
    return 1
}

# Preflight route check for one opposite-rank /32 destination.
# Prints "absent" if no /32 route exists, "matches" if an identical direct
# device route exists, and fails non-zero if a conflicting route exists.
inspect_route_slot() {
    local dst_ip="$1"
    local loc_dev="$2"
    local out dst_re dev_re line_count

    out=$(ip route show exact "${dst_ip}/32" 2>&1) || {
        echo "FAIL: ip route show exact ${dst_ip}/32 failed: ${out}" >&2
        return 1
    }
    if [[ -z "$out" ]]; then
        printf 'absent'
        return 0
    fi
    line_count=$(awk 'NF { c++ } END { print c + 0 }' <<<"$out")
    dst_re=$(escape_ere "$dst_ip")
    dev_re=$(escape_ere "$loc_dev")
    if (( line_count == 1 )) \
        && grep -qE "^${dst_re}(/32)?[[:space:]]+dev[[:space:]]+${dev_re}([[:space:]]|$)" <<<"$out" \
        && ! grep -qw 'via' <<<"$out"; then
        printf 'matches'
        return 0
    fi
    echo "FAIL: conflicting route already exists for ${dst_ip}/32 (expected direct dev ${loc_dev}): ${out}" >&2
    return 1
}

# Preflight neighbor check for one opposite-rank destination on loc_dev.
# Prints "absent", "dynamic" (non-permanent entry safe to replace), or
# "matches_permanent" (permanent entry with the expected MAC). Fails non-zero
# if a pre-existing permanent neighbor has a different MAC or multiple entries exist.
inspect_neigh_slot() {
    local dst_ip="$1"
    local loc_dev="$2"
    local nh_mac="$3"
    local out mac_re line_count

    out=$(ip neigh show to "$dst_ip" dev "$loc_dev" 2>&1) || {
        echo "FAIL: ip neigh show for ${dst_ip} on ${loc_dev} failed: ${out}" >&2
        return 1
    }
    if [[ -z "$out" ]]; then
        printf 'absent'
        return 0
    fi
    line_count=$(awk 'NF { c++ } END { print c + 0 }' <<<"$out")
    if (( line_count != 1 )); then
        echo "FAIL: conflicting neighbor entries already exist for ${dst_ip} on ${loc_dev}: ${out}" >&2
        return 1
    fi
    mac_re=$(escape_ere "$nh_mac")
    if grep -qw 'PERMANENT' <<<"$out"; then
        if grep -qiE "(^|[[:space:]])lladdr[[:space:]]+${mac_re}([[:space:]]|$)" <<<"$out"; then
            printf 'matches_permanent'
            return 0
        fi
        echo "FAIL: conflicting PERMANENT neighbor already exists for ${dst_ip} on ${loc_dev} (expected lladdr ${nh_mac}): ${out}" >&2
        return 1
    fi
    printf 'dynamic'
    return 0
}

HAS_OWNERSHIP_STATE=0
OWNED_R0_ROUTE=0
OWNED_R0_NEIGH=0
OWNED_R1_ROUTE=0
OWNED_R1_NEIGH=0

load_ownership_state() {
    HAS_OWNERSHIP_STATE=0
    OWNED_R0_ROUTE=0
    OWNED_R0_NEIGH=0
    OWNED_R1_ROUTE=0
    OWNED_R1_NEIGH=0
    if [[ ! -f "$STATE_FILE" ]]; then
        return 0
    fi
    HAS_OWNERSHIP_STATE=1
    local key val
    while IFS='=' read -r key val; do
        case "$key" in
            OWNED_R0_ROUTE) OWNED_R0_ROUTE="${val:-0}" ;;
            OWNED_R0_NEIGH) OWNED_R0_NEIGH="${val:-0}" ;;
            OWNED_R1_ROUTE) OWNED_R1_ROUTE="${val:-0}" ;;
            OWNED_R1_NEIGH) OWNED_R1_NEIGH="${val:-0}" ;;
        esac
    done <"$STATE_FILE"
}

save_ownership_state() {
    local state_dir tmp_file
    state_dir=$(dirname "$STATE_FILE")
    mkdir -p "$state_dir"
    tmp_file="${STATE_FILE}.tmp.$$"
    cat >"$tmp_file" <<EOF
OWNED_R0_ROUTE=${OWNED_R0_ROUTE}
OWNED_R0_NEIGH=${OWNED_R0_NEIGH}
OWNED_R1_ROUTE=${OWNED_R1_ROUTE}
OWNED_R1_NEIGH=${OWNED_R1_NEIGH}
EOF
    mv -f "$tmp_file" "$STATE_FILE"
}

verify_tc_rule() {
    local dev="$1"
    local expected_in_mac="$2"
    local expected_ip="$3"
    local out_dev="$4"
    local expected_dst_mac="$5"
    local expected_src_mac="$6"
    local out stanza
    out=$(tc -s filter show dev "$dev" ingress chain 0 pref "$PRIO_BASE" 2>&1) || {
        echo "FAIL: tc filter show failed on ${dev} chain 0 pref ${PRIO_BASE}: ${out}" >&2
        return 1
    }
    if ! stanza=$(extract_handle1_stanza <<<"$out"); then
        echo "FAIL: multiple tc ingress chain 0 handle 0x1 filters on ${dev} at pref ${PRIO_BASE}" >&2
        return 1
    fi
    if [[ -z "$stanza" ]]; then
        echo "FAIL: no tc ingress filter on ${dev} at chain 0 pref ${PRIO_BASE} handle 0x1" >&2
        return 1
    fi
    echo "$stanza"
    check_tc_rule_stanza "$dev" "$stanza" "$expected_in_mac" "$expected_ip" "$out_dev" "$expected_dst_mac" "$expected_src_mac" 1 1
}

verify_route_and_neigh() {
    local dst_ip="$1"
    local loc_dev="$2"
    local nh_mac="$3"
    local route_out neigh_out
    route_out=$(ip route get "$dst_ip" 2>&1) || {
        echo "FAIL: ip route get ${dst_ip} failed: ${route_out}" >&2
        return 1
    }
    echo "$route_out"
    if ! grep -qw "dev ${loc_dev}" <<<"$route_out"; then
        echo "FAIL: route to ${dst_ip} does not egress via dev ${loc_dev}" >&2
        return 1
    fi
    neigh_out=$(ip neigh show to "$dst_ip" dev "$loc_dev" 2>&1) || {
        echo "FAIL: ip neigh show for ${dst_ip} on ${loc_dev} failed: ${neigh_out}" >&2
        return 1
    }
    echo "$neigh_out"
    if [[ -z "$neigh_out" ]] || ! grep -qi "lladdr ${nh_mac}" <<<"$neigh_out" || ! grep -qw 'PERMANENT' <<<"$neigh_out"; then
        echo "FAIL: missing PERMANENT neighbor ${dst_ip} lladdr ${nh_mac} on ${loc_dev}" >&2
        return 1
    fi
    return 0
}

case "$MODE" in
    verify)
        echo "=== Rank $RANK ConnectX-7 hairpin verification (transit rail $TR_RAIL: $CCW_PEER <-> $CW_PEER) ==="
        failures=0
        echo "--- tc ingress pref $PRIO_BASE ($TR_CCW_DEV -> $TR_CW_DEV, dst $TR_CW_DST_IP) ---"
        verify_tc_rule "$TR_CCW_DEV" "$TR_CCW_MAC" "$TR_CW_DST_IP" "$TR_CW_DEV" "$TR_CW_NH_MAC" "$TR_CW_MAC" || failures=$((failures + 1))
        echo "--- tc ingress pref $PRIO_BASE ($TR_CW_DEV -> $TR_CCW_DEV, dst $TR_CCW_DST_IP) ---"
        verify_tc_rule "$TR_CW_DEV" "$TR_CW_MAC" "$TR_CCW_DST_IP" "$TR_CCW_DEV" "$TR_CCW_NH_MAC" "$TR_CCW_MAC" || failures=$((failures + 1))
        echo "--- static routes & permanent neighbors to opposite rank $OPP_PEER ---"
        verify_route_and_neigh "$R0_DST_IP" "$R0_LOC_DEV" "$R0_NH_MAC" || failures=$((failures + 1))
        verify_route_and_neigh "$R1_DST_IP" "$R1_LOC_DEV" "$R1_NH_MAC" || failures=$((failures + 1))
        warn_plain_ethertype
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
        ;;
    teardown)
        echo "=== Tearing down ConnectX-7 hairpin rules on rank $RANK ==="
        ccw_slot=$(inspect_hairpin_slot "$TR_CCW_DEV" "$TR_CCW_MAC" "$TR_CW_DST_IP" "$TR_CW_DEV" "$TR_CW_NH_MAC" "$TR_CW_MAC")
        cw_slot=$(inspect_hairpin_slot "$TR_CW_DEV" "$TR_CW_MAC" "$TR_CCW_DST_IP" "$TR_CCW_DEV" "$TR_CCW_NH_MAC" "$TR_CCW_MAC")
        load_ownership_state
        r0_route="untracked"
        r0_neigh="untracked"
        r1_route="untracked"
        r1_neigh="untracked"
        if (( OWNED_R0_ROUTE )); then
            r0_route=$(inspect_route_slot "$R0_DST_IP" "$R0_LOC_DEV")
        fi
        if (( OWNED_R0_NEIGH )); then
            r0_neigh=$(inspect_neigh_slot "$R0_DST_IP" "$R0_LOC_DEV" "$R0_NH_MAC")
        fi
        if (( OWNED_R1_ROUTE )); then
            r1_route=$(inspect_route_slot "$R1_DST_IP" "$R1_LOC_DEV")
        fi
        if (( OWNED_R1_NEIGH )); then
            r1_neigh=$(inspect_neigh_slot "$R1_DST_IP" "$R1_LOC_DEV" "$R1_NH_MAC")
        fi
        if [[ "$ccw_slot" == "owned" ]]; then
            run_cmd tc filter del dev "$TR_CCW_DEV" ingress chain 0 protocol "$TC_PROTO" pref "$PRIO_BASE" handle 1 flower
        fi
        if [[ "$cw_slot" == "owned" ]]; then
            run_cmd tc filter del dev "$TR_CW_DEV" ingress chain 0 protocol "$TC_PROTO" pref "$PRIO_BASE" handle 1 flower
        fi
        if [[ "$r0_route" == "matches" ]]; then
            run_cmd ip route del "${R0_DST_IP}/32" dev "$R0_LOC_DEV" || true
        fi
        if [[ "$r0_neigh" == "matches_permanent" ]]; then
            run_cmd ip neigh del "$R0_DST_IP" dev "$R0_LOC_DEV" || true
        fi
        if [[ "$r1_route" == "matches" ]]; then
            run_cmd ip route del "${R1_DST_IP}/32" dev "$R1_LOC_DEV" || true
        fi
        if [[ "$r1_neigh" == "matches_permanent" ]]; then
            run_cmd ip neigh del "$R1_DST_IP" dev "$R1_LOC_DEV" || true
        fi
        if (( HAS_OWNERSHIP_STATE )); then
            rm -f "$STATE_FILE"
        fi
        ;;
    dry-run|apply)
        echo "=== Configuring ConnectX-7 ASIC hairpin on rank $RANK (mode: $MODE) ==="
        ccw_slot="owned"
        cw_slot="owned"
        r0_route="absent"
        r0_neigh="absent"
        r1_route="absent"
        r1_neigh="absent"
        if [[ "$MODE" == "apply" ]]; then
            ccw_slot=$(inspect_hairpin_slot "$TR_CCW_DEV" "$TR_CCW_MAC" "$TR_CW_DST_IP" "$TR_CW_DEV" "$TR_CW_NH_MAC" "$TR_CW_MAC")
            cw_slot=$(inspect_hairpin_slot "$TR_CW_DEV" "$TR_CW_MAC" "$TR_CCW_DST_IP" "$TR_CCW_DEV" "$TR_CCW_NH_MAC" "$TR_CCW_MAC")
            r0_route=$(inspect_route_slot "$R0_DST_IP" "$R0_LOC_DEV")
            r0_neigh=$(inspect_neigh_slot "$R0_DST_IP" "$R0_LOC_DEV" "$R0_NH_MAC")
            r1_route=$(inspect_route_slot "$R1_DST_IP" "$R1_LOC_DEV")
            r1_neigh=$(inspect_neigh_slot "$R1_DST_IP" "$R1_LOC_DEV" "$R1_NH_MAC")
            load_ownership_state
            if [[ "$r0_route" == "absent" ]]; then
                OWNED_R0_ROUTE=1
            fi
            if [[ "$r0_neigh" == "absent" || "$r0_neigh" == "dynamic" ]]; then
                OWNED_R0_NEIGH=1
            fi
            if [[ "$r1_route" == "absent" ]]; then
                OWNED_R1_ROUTE=1
            fi
            if [[ "$r1_neigh" == "absent" || "$r1_neigh" == "dynamic" ]]; then
                OWNED_R1_NEIGH=1
            fi
        fi
        echo "# Endpoint routes to opposite rank $OPP_PEER:"
        echo "#   Rail 0: $R0_LOC_DEV -> $R0_DST_IP (next-hop MAC $R0_NH_MAC)"
        echo "#   Rail 1: $R1_LOC_DEV -> $R1_DST_IP (next-hop MAC $R1_NH_MAC)"
        if [[ "$r0_route" != "matches" ]]; then
            run_cmd ip route replace "${R0_DST_IP}/32" dev "$R0_LOC_DEV"
        fi
        if [[ "$r0_neigh" != "matches_permanent" ]]; then
            run_cmd ip neigh replace "$R0_DST_IP" lladdr "$R0_NH_MAC" dev "$R0_LOC_DEV" nud permanent
        fi
        if [[ "$r1_route" != "matches" ]]; then
            run_cmd ip route replace "${R1_DST_IP}/32" dev "$R1_LOC_DEV"
        fi
        if [[ "$r1_neigh" != "matches_permanent" ]]; then
            run_cmd ip neigh replace "$R1_DST_IP" lladdr "$R1_NH_MAC" dev "$R1_LOC_DEV" nud permanent
        fi
        if [[ "$MODE" == "apply" ]]; then
            save_ownership_state
        fi

        echo "# Hardware-offloaded (skip_sw) transit hairpin on rail $TR_RAIL ($CCW_PEER <-> $CW_PEER):"
        run_cmd tc qdisc replace dev "$TR_CCW_DEV" clsact
        run_cmd tc qdisc replace dev "$TR_CW_DEV" clsact

        # Delete only our owned chain 0 flower handle 1 down to refcnt = 0 before re-adding so a
        # port bounce cannot leave mlx5e_hairpin_entry pinned to a stale SQ, without touching
        # any other handle or chain sharing pref $PRIO_BASE.
        if [[ "$ccw_slot" == "owned" ]]; then
            run_cmd tc filter del dev "$TR_CCW_DEV" ingress chain 0 protocol "$TC_PROTO" pref "$PRIO_BASE" handle 1 flower
        fi
        if [[ "$cw_slot" == "owned" ]]; then
            run_cmd tc filter del dev "$TR_CW_DEV" ingress chain 0 protocol "$TC_PROTO" pref "$PRIO_BASE" handle 1 flower
        fi

        # Transit CCW -> CW and CW -> CCW
        install_hairpin_rule "$TR_CCW_DEV" "$TR_CCW_MAC" "$TR_CW_DST_IP" "$TR_CW_DEV" "$TR_CW_NH_MAC" "$TR_CW_MAC"
        install_hairpin_rule "$TR_CW_DEV" "$TR_CW_MAC" "$TR_CCW_DST_IP" "$TR_CCW_DEV" "$TR_CCW_NH_MAC" "$TR_CCW_MAC"

        if [[ "$MODE" == "apply" ]]; then
            warn_plain_ethertype
            echo "Applied. Run with --verify to confirm 'in_hw' offload, routes, and permanent neighbors."
        fi
        ;;
esac
