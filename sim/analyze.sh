#!/usr/bin/env bash
# summarises sim results and draws each round as a timeline. needs jq.
#
#   sim/analyze.sh target/sim/results.jsonl                 # text summary per round
#   sim/analyze.sh target/sim/results.jsonl --html out.html # plus a timeline page
#   sim/analyze.sh target/sim/sweep.jsonl --csv             # one row per round, for sweeps
set -euo pipefail

usage() {
    echo "usage: $0 <results.jsonl>... [--html <out.html>] [--csv]" >&2
    exit 1
}

files=()
html_out=""
csv=false
while [ $# -gt 0 ]; do
    case $1 in
    --html)
        [ $# -ge 2 ] || usage
        html_out=$2
        shift 2
        ;;
    --csv)
        csv=true
        shift
        ;;
    -h | --help) usage ;;
    *)
        files+=("$1")
        shift
        ;;
    esac
done
[ ${#files[@]} -gt 0 ] || usage
command -v jq >/dev/null || {
    echo "analyze.sh needs jq" >&2
    exit 1
}

# shared jq helpers, prepended to every program below
lib='
def ms: (.end_microseconds - .start_microseconds) / 1000;
def r1: . * 10 | round / 10;
def r0: round;
def group: sub("_[0-9]+$"; "");
def role: sub("-[0-9]+$"; "");
def kind:
  if has("cpu_microseconds") then "compute"
  elif (.name | startswith("upload_")) then "send"
  else "receive" end;
def median:
  sort | if length == 0 then null
  elif length % 2 == 1 then .[(length - 1) / 2]
  else (.[length / 2 - 1] + .[length / 2]) / 2 end;
def mbit_per_s:
  ((.end_microseconds - .start_microseconds) / 1e6) as $secs
  | if (.bytes // 0) > 0 and $secs > 0 then .bytes * 8 / $secs / 1e6 else null end;
# time covered by at least one span
def busy_ms:
  map([.start_microseconds, .end_microseconds]) | sort
  | reduce .[] as [$s, $e] ({total: 0, end: null};
      if .end == null or $s > .end then .total += $e - $s | .end = $e
      elif $e > .end then .total += $e - .end | .end = $e
      else . end)
  | .total / 1000;
def start_microseconds: .phases[0].start_microseconds;
def end_microseconds: .phases[-1].end_microseconds;
def round_ms: (end_microseconds - start_microseconds) / 1000;
def by_role: [.nodes[] | select(has("usage"))] | group_by(.node | role) | map({role: (.[0].node | role), nodes: .});
'

# one round as text: a header, then tab separated tables that column lines up
summary() {
    local report=$1
    jq -r "$lib"'
      "round \(.round)\(if .label != "" then " [\(.label)]" else "" end): \(.setup.servers) servers, \(.setup.clients) clients, \(.setup.messages) messages of \(.setup.message_bytes) bytes, total \(round_ms | r0) ms",
      "  phases: \([.phases[] | "\(.name) \(ms | r0) ms"] | join(", "))"
    ' <<<"$report"
    echo
    jq -r "$lib"'
      ["step", "n", "median ms", "max ms", "slowest", "MB", "Mbit/s", "cores"],
      ([.nodes[] | .node as $node | .spans[] | {node: $node, role: ($node | role), group: (.name | group), span: .}]
       | group_by([.role, .group]) | .[]
       | (map(.span)) as $spans
       | [
           "\(.[0].role) \(.[0].group)",
           ($spans | length),
           ($spans | map(ms) | median | r1),
           ($spans | map(ms) | max | r1),
           (max_by(.span | ms) | .node),
           (($spans | map(.bytes // 0) | add) / 1e6 | . * 100 | round / 100),
           ([$spans[] | mbit_per_s | select(. != null)] | median // 0 | r1),
           ([$spans[] | select(has("cpu_microseconds") and ms > 0) | .cpu_microseconds / 1000 / ms] | median // 0 | r1)
         ])
      | @tsv
    ' <<<"$report" | column -t -s $'\t' -R 2,3,4,6,7,8 | sed 's/^/  /'
    echo
    echo "  share of the round each role spends busy (median over nodes):"
    jq -r "$lib"'
      round_ms as $total
      | .nodes | group_by(.node | role) | .[]
      | [(.[0].node | role), "\(map(.spans | busy_ms / $total) | median * 100 | r0)%"] | @tsv
    ' <<<"$report" | column -t -s $'\t' -R 2 | sed 's/^/    /'
    if jq -e 'any(.nodes[]; has("usage"))' <<<"$report" >/dev/null; then
        echo
        echo "  whole-process use per node since the previous report:"
        jq -r "$lib"'
          ["role", "n", "cpu ms", "max", "peak MB", "max", "sent MB", "recv MB", "link"],
          (by_role[]
           | (.nodes | map(.usage)) as $u
           | ([$u[] | .peak_rss_bytes // empty | . / 1e6]) as $peak
           | [
               .role,
               ($u | length),
               ($u | map(.cpu_microseconds / 1000) | median | r0),
               ($u | map(.cpu_microseconds / 1000) | max | r0),
               ($peak | median // 0 | r0),
               ($peak | max // 0 | r0),
               ($u | map((.sent_bytes // 0) / 1e6) | median | r1),
               ($u | map((.received_bytes // 0) / 1e6) | median | r1),
               (.nodes[0].link // {} | to_entries | map("\(.key) \(.value)") | join(" ") | if . == "" then "unshaped" else . end)
             ])
          | @tsv
        ' <<<"$report" | column -t -s $'\t' -R 2,3,4,5,6,7,8 | sed 's/^/    /'
    fi
    echo
}

if $csv; then
    jq -rs "$lib"'
      map(
        . as $r
        | ([.nodes[] | .spans[]] | group_by(.name | group) | map({key: (.[0].name | group), value: .}) | from_entries) as $spans
        | def med($name; f): if $spans[$name] then ($spans[$name] | map(f) | median | r1) else null end;
        {label, round} + .setup + {total_ms: round_ms}
        + ([.phases[] | {key: "\(.name)_ms", value: (ms | r1)}] | from_entries)
        + {
            post_kb: med("upload_post"; .bytes / 1e3),
            recipient_download_mb: ([($spans.download_post // [])[], ($spans.download_entry // [])[] | .bytes] | add // 0 | . / 1e6 | . * 100 | round / 100)
          }
        + ([("client_round", "server_round", "recover") as $n | {key: "\($n)_ms", value: med($n; ms)}] | from_entries)
        + ([by_role[] | .role as $role | (.nodes | map(.usage)) as $u
            | {key: "\($role)_cpu_ms", value: ($u | map(.cpu_microseconds) | max / 1000 | r1)},
              {key: "\($role)_peak_mb", value: ([$u[] | .peak_rss_bytes // empty] | if length > 0 then max / 1e6 | r1 else null end)},
              {key: "\($role)_sent_mb", value: ($u | map(.sent_bytes // 0) | max / 1e6 | . * 100 | round / 100)},
              {key: "\($role)_received_mb", value: ($u | map(.received_bytes // 0) | max / 1e6 | . * 100 | round / 100)},
              (.nodes[0].link // {} | to_entries[] | {key: "\($role)_\(.key)", value})
           ] | from_entries)
      )
      | (reduce (.[] | keys_unsorted[]) as $k ([]; if index([$k]) then . else . + [$k] end)) as $fields
      | ($fields | @csv), (.[] | . as $row | $fields | map($row[.]) | @csv)
    ' "${files[@]}"
    exit 0
fi

rounds=$(jq -c . "${files[@]}")
while IFS= read -r report; do
    summary "$report"
done <<<"$rounds"

[ -n "$html_out" ] || exit 0

# one svg per round: a lane per node, spans that overlap on one node stack into sub-rows
svg() {
    jq -r "$lib"'
      960 as $width | 110 as $label_w | 10 as $lane_h | 6 as $gap
      | ($width - $label_w - 16) as $plot_w
      | start_microseconds as $start | end_microseconds as $end
      | def x: $label_w + (. - $start) / ([$end - $start, 1] | max) * $plot_w;
        def f1: . * 10 | round / 10;
        def lanes:
          sort_by(.start_microseconds)
          | reduce .[] as $s ({ends: [], placed: []};
              (.ends | to_entries | map(select($s.start_microseconds >= .value)) | first | .key) as $free
              | if $free == null then .placed += [{lane: (.ends | length), span: $s}] | .ends += [$s.end_microseconds]
                else .placed += [{lane: $free, span: $s}] | .ends[$free] = $s.end_microseconds end);
      (reduce .nodes[] as $n ({y: 28, rows: []};
          ($n.spans | lanes) as $l
          | .rows += [{name: $n.node, top: .y, placed: $l.placed}]
          | .y += ([($l.ends | length), 1] | max) * $lane_h + $gap)) as $layout
      | ($layout.y + 8) as $height
      | "<svg viewBox=\"0 0 \($width) \($height)\" role=\"img\" aria-label=\"timeline of round \(.round)\">",
        # short phases would print on top of the next label, so they go unlabelled
        (reduce .phases[] as $p ({last: -1e9, out: []};
            ($p.start_microseconds | x) as $px
            | .out += ["<line x1=\"\($px | f1)\" x2=\"\($px | f1)\" y1=\"14\" y2=\"\($height)\" class=\"grid\"/>"]
            | if $px - .last > 70 and ($p.end_microseconds | x) - $px > 20 then
                .out += ["<text x=\"\($px + 3 | f1)\" y=\"12\" class=\"axis\">\($p.name | @html)</text>"] | .last = $px
              else . end)
         | .out[]),
        "<text x=\"\($width - 16)\" y=\"12\" class=\"axis\" text-anchor=\"end\">\(round_ms | round) ms</text>",
        ($layout.rows[] as $row
         | "<text x=\"\($label_w - 8)\" y=\"\($row.top + $lane_h - 1)\" class=\"label\" text-anchor=\"end\">\($row.name | @html)</text>",
           ($row.placed[] | .span as $s
            | ($s.start_microseconds | x) as $x0
            | ([($s.end_microseconds | x) - $x0, 1.5] | max) as $w
            | ("\($row.name) · \($s.name) · \($s | ms | f1) ms"
               + (if ($s.bytes // 0) > 0 then " · \($s.bytes / 1e3 | f1) kB"
                    + ($s | mbit_per_s | if . then " · \(f1) Mbit/s" else "" end) else "" end)
               + (if ($s | has("cpu_microseconds")) and ($s | ms) > 0 then " · \($s.cpu_microseconds / 1000 / ($s | ms) | f1) cores" else "" end)) as $tip
            | "<rect x=\"\($x0 | f1)\" y=\"\($row.top + .lane * $lane_h | f1)\" width=\"\($w | f1)\" height=\"\($lane_h - 2)\" rx=\"2\" class=\"\($s | kind)\" data-tip=\"\($tip | @html)\"/>")),
        "</svg>"
    ' <<<"$1"
}

{
    cat <<'HTML'
<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sim timeline</title>
<style>
:root { color-scheme: light; --surface: #fcfcfb; --text: #0b0b0b; --muted: #52514e; --grid: #e4e3df;
  --compute: #2a78d6; --send: #eb6834; --receive: #1baf7a; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark;
  --surface: #1a1a19; --text: #f0efec; --muted: #c3c2b7; --grid: #383835;
  --compute: #3987e5; --send: #d95926; --receive: #199e70; } }
:root[data-theme="dark"] { color-scheme: dark; --surface: #1a1a19; --text: #f0efec; --muted: #c3c2b7;
  --grid: #383835; --compute: #3987e5; --send: #d95926; --receive: #199e70; }
body { background: var(--surface); color: var(--text); font: 14px/1.4 system-ui, sans-serif; margin: 0; padding: 16px; }
h2 { font-size: 15px; margin: 24px 0 4px; } p { color: var(--muted); margin: 0 0 8px; }
.legend { display: flex; gap: 16px; color: var(--muted); margin-bottom: 8px; }
.legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 6px; vertical-align: -1px; background: var(--c); }
.chart { overflow-x: auto; } svg { width: 100%; min-width: 640px; height: auto; display: block; }
.label, .axis { fill: var(--muted); font-size: 10px; } .grid { stroke: var(--grid); stroke-width: 1; }
.compute { fill: var(--compute); } .send { fill: var(--send); } .receive { fill: var(--receive); }
rect:hover { stroke: var(--text); stroke-width: 1; }
pre { color: var(--muted); font-size: 12px; overflow-x: auto; }
#tip { position: fixed; pointer-events: none; background: var(--surface); color: var(--text); border: 1px solid var(--grid);
  border-radius: 4px; padding: 4px 8px; font-size: 12px; display: none; }
</style></head><body>
<div class="legend"><span style="--c: var(--compute)">compute</span><span style="--c: var(--send)">sending</span><span style="--c: var(--receive)">receiving</span></div>
HTML
    while IFS= read -r report; do
        jq -r '"<h2>Round \(.round)\(if .label != "" then " · \(.label | @html)" else "" end)</h2>"' <<<"$report"
        echo '<div class="chart">'
        svg "$report"
        echo '</div>'
        printf '<pre>%s</pre>\n' "$(summary "$report" | jq -Rrs @html)"
    done <<<"$rounds"
    cat <<'HTML'
<div id="tip"></div>
<script>
const tip = document.getElementById("tip");
document.addEventListener("mousemove", (e) => {
  const t = e.target.dataset && e.target.dataset.tip;
  if (!t) { tip.style.display = "none"; return; }
  tip.textContent = t; tip.style.display = "block";
  tip.style.left = Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = (e.clientY + 12) + "px";
});
</script></body></html>
HTML
} >"$html_out"
echo "timeline written to $html_out" >&2
