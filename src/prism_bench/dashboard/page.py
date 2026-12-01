# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The evidence page: `render_evidence` turns a `Summary` into one self-contained
`evidence.html` that holds what the run explorer does not show, the verdict and its
gates, the plan criteria, the loop answer, the POSIX semantics, the unpromised
hazards, the independent cross-checks, the campaigns' attempts, the replication,
the issues, the agents-per-node sweeps, the lead map, the records, the tool
binaries, the builds, the disclosure, and the workload profiles, in the order of
`SECTION_ORDER`. It also holds what every page of the report shares: `STYLE`,
and `embedded_json` and `chart_script` for the pages that draw charts."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from html import escape
from importlib import resources
from typing import get_args

from prism_bench.crosscheck import Verdict as XcheckVerdict
from prism_bench.crosscheck import as_expected, mode_note
from prism_bench.dashboard.common import (
    CHECK_GLYPHS,
    CheckState,
    dur,
    job_link,
    judging,
    one_host,
    op_meaning,
    rate_text,
    replication_cells,
    report_input_notes,
    sbatch_cell,
    target_names,
)
from prism_bench.disclosure import Disclosure, text_rows
from prism_bench.evidence import AGENT_SCENARIOS
from prism_bench.plan.evaluate import check_state
from prism_bench.record import Property, call_misses, check_counts
from prism_bench.scenarios.agent_profiles import Profile, mix_profiles, record_profiles
from prism_bench.scenarios.reposhape import tree_profiles
from prism_bench.scenarios.think import think_profiles
from prism_bench.source import read_shipped
from prism_bench.storage.faults import fault_counts, unjudged_text
from prism_bench.summary import (
    LOOP_NOTE,
    NOT_SET,
    AgentCostRow,
    Classification,
    FindingKind,
    FindingRow,
    GateRow,
    PhaseRow,
    RankRow,
    ReplicationState,
    RunRow,
    SemanticsRow,
    Summary,
    XcheckRow,
    _pct,
    agent_answers,
    control_placement,
    criteria_columns,
    criteria_count,
    criterion_cells,
    hazard_line,
    hazard_witness,
    job_scenarios,
    lead_answer,
    lead_value_text,
    loop_sheet,
    margin_text,
    several_targets,
    writeback_line,
    xcheck_rows_for,
)
from prism_bench.units import format_op_rate, latency_text, signed_duration

_LIGHT = (
    "--surface:#fcfcfb;--surface2:#f3f2ee;--page:#f9f9f7;--ink1:#0b0b0b;"
    "--ink2:#52514e;--ink3:#6b6a65;--grid:#e1e0d9;--axis:#c3c2b7;--s1:#2a78d6;"
    "--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;"
)
_DARK = (
    "--surface:#1a1a19;--surface2:#22221f;--page:#0d0d0d;--ink1:#f0efec;"
    "--ink2:#c3c2b7;--ink3:#898781;--grid:#2c2c2a;--axis:#383835;--s1:#3987e5;"
    "--s2:#d95926;--s3:#199e70;--s4:#c98500;"
)
"""The chart chrome, ink, and categorical slots of the dataviz reference palette,
light and dark, whose first four slots validate for every adjacent pair of
series."""
_BASE_STYLE = """\
body{margin:0;background:var(--page);color:var(--ink1);\
font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
h1,h2,h3,b,th{font-weight:600}
.bar{position:sticky;top:0;z-index:2;display:flex;align-items:center;gap:20px;\
padding:12px 24px;background:var(--surface);border-bottom:1px solid var(--grid)}
.bar nav{display:flex;flex-wrap:wrap;gap:4px 16px;flex:1}
.bar a{color:var(--ink2);text-decoration:none}.bar a:hover{color:var(--ink1)}
.bar details{position:relative;margin:0}.bar details div{position:absolute;\
right:0;top:28px;display:flex;flex-direction:column;gap:4px;padding:8px 12px;\
background:var(--surface);border:1px solid var(--grid);border-radius:4px;\
white-space:nowrap}
.bar button{font:inherit;color:var(--ink2);background:none;\
border:1px solid var(--grid);border-radius:4px;padding:4px 12px;cursor:pointer}
main{max-width:1160px;margin:0 auto;padding:8px 24px 48px}
section{background:var(--surface);border:1px solid var(--grid);border-radius:8px;\
padding:20px 24px;margin:16px 0;overflow-x:auto}
h1{font-size:28px;line-height:1.2;margin:4px 0 12px}h2{font-size:18px;margin:0 0 4px}
h3{font-size:15px;margin:20px 0 4px}a{color:var(--s1)}
.stamp small,.verdict small{display:block;\
color:var(--ink3);font-size:11px;letter-spacing:.08em;text-transform:uppercase}
p.q{color:var(--ink2);margin:0 0 12px}p.note{color:var(--ink3);margin:8px 0 0;\
max-width:90ch}p.answer{font-size:15px;margin:4px 0 16px;max-width:90ch}
p.lede{color:var(--ink2);font-size:15px;margin:8px 0;max-width:80ch}
.decision{display:grid;grid-template-columns:300px 1fr;gap:32px;align-items:start}
.decision aside{border-right:1px solid var(--grid);padding-right:24px}
.decision aside h2{font-size:15px;margin:20px 0 0}
.stamp{border-left:4px solid var(--axis);padding:12px 16px;border-radius:4px;\
background:var(--page)}.stamp b{display:block;font-size:20px;\
text-transform:uppercase;letter-spacing:.04em;margin:4px 0 8px}
.stamp p{margin:0;color:var(--ink2)}
.stamp.good{border-color:var(--good)}.stamp.warn{border-color:var(--warn)}\
.stamp.crit{border-color:var(--crit)}
i.key{display:inline-block;width:8px;height:8px;border-radius:2px;\
margin-right:8px}i.s1{background:var(--s1)}i.s2{background:var(--s2)}\
i.s3{background:var(--s3)}
.tier h3{margin:16px 0 0}.tier p.note{margin:0 0 4px}
.tier ul{list-style:none;padding:0;margin:0}.tier li{display:flex;gap:12px;\
align-items:baseline;padding:4px 0;border-bottom:1px solid var(--grid)}
.tier li small{display:block;color:var(--ink3);font-size:12px}
.badge{display:inline-block;min-width:48px;padding:0 8px;border-radius:12px;\
font-weight:500;font-size:12px;color:#0b0b0b;text-align:center;white-space:nowrap}
.badge.ok,.badge.good,.badge.pass{background:var(--good)}\
.badge.fail,.badge.crit{background:var(--crit);color:#fff}\
.badge.warn,.badge.inconclusive{background:var(--warn)}\
.badge.na,.badge.gray{background:var(--grid);color:var(--ink2)}\
.badge.none{color:var(--ink2)}
.issue{border:1px solid var(--grid);border-left:4px solid var(--axis);\
border-radius:4px;padding:12px 16px;margin:12px 0}.issue.crit{\
border-left-color:var(--crit)}.issue.warn{border-left-color:var(--warn)}
.issue header{display:flex;gap:12px;align-items:baseline}.issue p{margin:8px 0}
.issue .detail{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;\
color:var(--ink2);overflow-wrap:anywhere}.issue ul{font-size:12px;\
color:var(--ink2);max-height:240px;overflow:auto}
.ink1{fill:var(--ink1)}.ink2{fill:var(--ink2)}.ink3{fill:var(--ink3)}
.grid{stroke:var(--grid);stroke-width:1}.whisk{stroke:var(--ink2);stroke-width:1}
.ref{stroke:var(--ink3);stroke-width:1px}
.lmuted{stroke:var(--ink3);stroke-opacity:.55}
.scroll{overflow-x:auto}
.s1{fill:var(--s1)}.s2{fill:var(--s2)}.s3{fill:var(--s3)}.s4{fill:var(--s4)}\
.sk{fill:var(--ink2)}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}\
.line.alt{stroke-dasharray:6 3}.leader{stroke:var(--ink3);stroke-width:1}
.l1{stroke:var(--s1)}.l2{stroke:var(--s2)}.l3{stroke:var(--s3)}.l4{stroke:var(--s4)}\
.lk{stroke:var(--ink2)}
.mark{stroke:var(--surface);stroke-width:2}.hollow{fill:var(--surface);stroke-width:2}
.hollow.crit{fill:var(--surface);stroke:var(--crit)}
details{margin-top:8px}summary{color:var(--ink2);cursor:pointer}
table{border-collapse:collapse;font-size:12px;margin-top:8px;\
font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--grid);padding:4px 8px;text-align:left;\
vertical-align:top}
.filters{display:flex;gap:8px;margin:8px 0}.filters input,.filters select{\
font:inherit;padding:4px 8px;border:1px solid var(--grid);border-radius:4px;\
background:var(--surface);color:var(--ink1)}.filters input{flex:1}
#ledger .err{color:var(--crit)}#ledger details{margin:0}#ledger td{white-space:nowrap}
#ledger td:nth-child(2),#ledger td:last-child{white-space:normal}
pre{background:var(--page);border:1px solid var(--grid);border-radius:4px;\
padding:12px;overflow-x:auto}
@media print{.bar{display:none}body,section{background:#fff}}
@media (max-width:900px){.decision{grid-template-columns:1fr}\
.decision aside{border:none;padding:0}}
"""
_FILLS: dict[str, tuple[str, str]] = {
    "mid": ("#f0efec", "#383835"),
    "d1": ("#f2a9a8", "#7a3333"),
    "d2": ("#e34948", "#e34948"),
    "d3": ("#b4302f", "#b4302f"),
    "u1": ("#b7d3f6", "#22436b"),
    "u2": ("#5598e7", "#5598e7"),
    "good": ("#0ca30c", "#0ca30c"),
    "warn": ("#9a6400", "#fab219"),
    "crit": ("#d03b3b", "#d03b3b"),
    "q1": ("#e1ddf3", "#aaa4c6"),
    "q2": ("#c4bbe8", "#8d84b8"),
    "q3": ("#a194d6", "#7166a6"),
    "q4": ("#7d6bc0", "#574b91"),
    "q5": ("#5a46a3", "#40357a"),
}
"""The rank load, status, and scoreboard fills, light then dark. Each is the custom
property `--<name>` and the class `.<name>`. `q1` to `q5` are one muted violet, a
hue no series slot or status uses, light to dark on both themes, so a darker cell
is a better one. The dark theme's steps are less saturated."""


def _theme_css(k: int, scope: str) -> str:
    """Return the chrome and `_FILLS` custom properties of theme `k`, 0 for light
    and 1 for dark, on the selector `scope`."""
    props = (_LIGHT, _DARK)[k] + "".join(
        f"--{name}:{fill[k]};" for name, fill in _FILLS.items()
    )
    scheme = ("light", "dark")[k]
    return f"{scope}{{color-scheme:{scheme};{props}}}"


STYLE = (
    f"{_theme_css(0, ':root')}\n"
    "@media (prefers-color-scheme:dark){"
    f"{_theme_css(1, ':root:where(:not([data-theme=light]))')}}}\n"
    f"{_theme_css(1, ':root[data-theme=dark]')}\n"
    f"{_BASE_STYLE}"
    + "".join(f".{name}{{fill:var(--{name})}}" for name in _FILLS)
    + "\n"
)
"""Every color is a custom property: light on `:root`, dark under
`prefers-color-scheme` unless the theme button chose light, and dark when it
chose dark, as the dataviz reference palette scopes them."""


def embedded_json(doc: object) -> str:
    """Return `doc` as the JSON of a `<script type="application/json">` element:
    sorted keys, no spaces, and each `<` escaped, so no `</script>` in a string
    ends the element. Raises nothing for a JSON-ready `doc`."""
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return text.replace("<", "\\u003c")


def chart_script(name: str) -> str:
    """Return chart.js, the chart code the pages share, then the page script
    `name` of this package. Raises `IoError` kind `io_error` if either read fails
    or either script is not UTF-8."""
    return "".join(
        read_shipped(resources.files(__package__).joinpath(f))
        for f in ("chart.js", name)
    )


_RUN_INDEX = "explorer/index.html"
"""The run explorer's run index, relative to the evidence page."""
STAMPS: dict[Classification, tuple[str, str]] = {
    "qualification pass": (
        "good",
        "Every plan criterion and built-in check held on these records.",
    ),
    "qualification fail": (
        "crit",
        "A plan criterion or built-in check failed. The issues register names it.",
    ),
    "qualification inconclusive": (
        "warn",
        "The records cannot decide the plan. The issues register names why.",
    ),
    "incomplete": (
        "crit",
        (
            "A record failed, was skipped, ended without final findings, or holds a kept "
            "defect. The Execution gates say which."
        ),
    ),
    "first pass": (
        "warn",
        (
            "Some workloads ran fewer than 3 times, so their min to max may not show "
            "how far a result moves between runs."
        ),
    ),
    "repeatable": (
        "good",
        (
            "Every workload ran at least 3 times, so each min to max shows how far a "
            "result moves between runs."
        ),
    ),
}
"""Each classification's status class and what it allows a reader to claim."""
TIERS = (
    ("execution", "Execution", "Did every run and op finish?"),
    ("measurement", "Measurement", "Does the timing support the numbers?"),
    ("qualification", "Qualification", "Can the evidence support a claim?"),
)
_GATE_GLYPHS = {"ok": "✓", "warn": "!", "fail": "✗", "n/a": "–"}
_SEVERITY = {"critical": ("crit", "✗"), "warning": ("warn", "!"), "info": ("gray", "i")}
BADGES = {"pass": "✓ pass", "fail": "✗ fail", "inconclusive": "? inconclusive"}
"""The words of each verdict's badge, glyph first."""
_MAX_RANKS = 1024


def render_evidence(summary: Summary, disclosure: Disclosure | None = None) -> str:
    """Return the evidence page of `summary` as one HTML document: `<!doctype
    html>`, one `<style>`, a top bar, one `<main>`, and one `<script>`. `<main>`
    holds the decision section, then each section of `SECTION_ORDER` that has a
    body, the disclosure only with `disclosure`, each a `<section>` with an id, an
    `<h2>` title, and its question. The top bar links to the run index, the
    decision, and each drawn section that `SECTION_ORDER` gives a word, and its
    Sections menu to every drawn section by its title. Every string from the
    summary is escaped. The page loads nothing, every link is to an id on the page
    or to the run index, and it reads in full without the script, which only
    switches the theme, filters the ledger, and opens every `<details>` before
    printing. Raises the `IoError` kind `io_error` and the `ValueError` of
    `read_profiles`."""
    bodies = {
        "criteria": _criteria(summary),
        "loop": _loop(summary),
        "posix": _semantics(summary),
        "hazards": _hazards(summary),
        "xchecks": _xchecks(summary),
        "survivorship": _survivorship(summary),
        "replication": _replication(summary),
        "scaling": _scaling(summary),
        "leadmap": _lead_map(summary),
        "evidence": _ledger(summary),
        "tools": _tools(summary),
        "clients": _clients(summary),
        "backend": _backend(summary),
        "provenance": _provenance(summary),
        "disclosure": None if disclosure is None else _disclosure(disclosure),
        "inputs": _inputs(summary),
    }
    drawn = {f"#{a}" for a, body in bodies.items() if body is not None}

    def link(f: FindingRow) -> str:
        found = _ISSUE_LINKS[f.kind]
        return found if found in drawn or found == _RUN_INDEX else "#evidence"

    bodies["issues"] = _issues(summary, link)
    parts = [f'<section id="decision">{_decision(summary)}</section>']
    nav = [(_RUN_INDEX, "Run index"), ("#decision", "Decision")]
    menu = [("#decision", "Decision")]
    for anchor, title, question, word in SECTION_ORDER:
        if (body := bodies[anchor]) is not None:
            parts.append(_section(anchor, title, question, body))
            menu.append((f"#{anchor}", title))
            if word is not None:
                nav.append((f"#{anchor}", word))
    bar = "".join(f'<a href="{a}">{t}</a>' for a, t in nav)
    sections = "".join(f'<a href="{a}">{t}</a>' for a, t in menu)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>prism evidence: {escape(summary.classification)}</title>"
        f"<style>{STYLE}</style></head><body>"
        f'<header class="bar"><b>PRISM evidence</b><nav>{bar}</nav>'
        f"<details><summary>Sections</summary><div>{sections}</div>"
        "</details>"
        '<button id="theme" type="button" hidden>Light or dark</button></header>'
        f"<main>{''.join(parts)}</main><script>{_SCRIPT}</script></body></html>\n"
    )


def _section(anchor: str, title: str, question: str, body: str) -> str:
    return (
        f'<section id="{anchor}"><h2>{title}</h2><p class="q">{question}</p>'
        f"{body}</section>"
    )


SECTION_ORDER: tuple[tuple[str, str, str, str | None], ...] = (
    (
        "criteria",
        "Plan criteria",
        "Which criteria held, failed, or were inconclusive, and why?",
        "Criteria",
    ),
    (
        "loop",
        "Loop answer",
        "Does each plane of the loop meet its requirement?",
        "Loop",
    ),
    (
        "posix",
        "POSIX semantics by mount",
        "Which POSIX properties held on each mount?",
        "POSIX",
    ),
    (
        "hazards",
        "Unpromised hazards",
        "What did the records count that the mounts do not promise to prevent?",
        None,
    ),
    (
        "xchecks",
        "Independent cross-checks",
        "Does an independent tool doing the same work agree with PRISM?",
        None,
    ),
    (
        "survivorship",
        "Survivorship",
        "Did every attempt of every campaign leave a record, and which did not?",
        "Attempts",
    ),
    (
        "replication",
        "Replication",
        "Do two campaigns of one plan agree within the system's A/A band?",
        "Replication",
    ),
    (
        "issues",
        "Issues and missing evidence",
        "What is wrong or missing, how bad is it, and where is the evidence?",
        "Issues",
    ),
    (
        "scaling",
        "Agent capacity",
        (
            "How much longer does an agent step take on shared storage than on "
            "node-local disk at the same density, and how many agents does a node "
            "run before it slows?"
        ),
        "Capacity",
    ),
    (
        "leadmap",
        "Lead map",
        "Which shared target leads each level of an agent sweep, and by how much?",
        None,
    ),
    (
        "evidence",
        "Evidence ledger",
        "Which records stand behind the numbers, and what did each run do?",
        "Evidence",
    ),
    (
        "tools",
        "Tool identity",
        "Which tool binaries did the nodes run?",
        None,
    ),
    (
        "clients",
        "Client identity",
        "Which filesystem client did the nodes run?",
        None,
    ),
    (
        "backend",
        "prism bytes vs backend bytes",
        "Did the storage backend see the bytes prism claims to have moved?",
        "Backend",
    ),
    (
        "provenance",
        "Reproduction and provenance",
        "Which builds wrote these records, and how do I rebuild this report?",
        "Provenance",
    ),
    (
        "disclosure",
        "Disclosure",
        "What did these records hold fixed, and can they stand beside another site's?",
        "Disclosure",
    ),
    (
        "inputs",
        "Inputs",
        "Which public workload profiles did these records use?",
        None,
    ),
)
"""The sections of the evidence page after the decision, in page order, so the
answers come before the ledger: each one's id, title, question, and the word
the top bar links it by, None for one that only the Sections menu lists."""
_ISSUE_LINKS: dict[FindingKind, str] = {
    "run failed": "#evidence",
    "job missing": "#evidence",
    "lost attempt": "#survivorship",
    "promise broken": "#posix",
    "promise inconclusive": "#posix",
    "verify mismatch": "#evidence",
    "unsettled record": "#evidence",
    "criterion failed": "#criteria",
    "backend over-report": "#backend",
    "mount drift": _RUN_INDEX,
    "client drift": _RUN_INDEX,
    "anchor drift": "#survivorship",
    "not replicated": "#replication",
    "mixed toolchain": _RUN_INDEX,
    "cross-check out of band": "#xchecks",
    "split target": "#evidence",
    "run skipped": "#evidence",
    "criterion inconclusive": "#criteria",
    "degraded timing": _RUN_INDEX,
    "work exhausted": _RUN_INDEX,
    "harness ceiling": _RUN_INDEX,
    "client not idle": "#evidence",
    "op errors": _RUN_INDEX,
    "tail stall": _RUN_INDEX,
    "slow op": _RUN_INDEX,
    "imbalanced": _RUN_INDEX,
    "promise not checked": "#posix",
    "unpromised violation": "#posix",
    "confounded comparison": _RUN_INDEX,
    "confounded sweep": _RUN_INDEX,
    "runs not interleaved": _RUN_INDEX,
    "few repeats": _RUN_INDEX,
    "superseded record": "#evidence",
    "unattributed record": "#evidence",
    "wrong work": "#evidence",
    "server addresses": _RUN_INDEX,
}
"""Where each finding kind's evidence is: a section of this page, or the run index,
whose run pages and compare page show the caveats, host drift, slow ops, ranks,
and repeats of each point."""
_SCRIPT = (
    "const r=document.documentElement,b=document.getElementById('theme');"
    "b.hidden=false;b.onclick=()=>{const d=r.dataset.theme?r.dataset.theme==='dark'"
    ":matchMedia('(prefers-color-scheme:dark)').matches;"
    "r.dataset.theme=d?'light':'dark'};"
    "const q=document.getElementById('ledger-q'),st=document.getElementById('ledger-s');"
    "if(q){document.getElementById('ledger-f').hidden=false;"
    "const params=new URLSearchParams(location.search),status=params.get('status');"
    "q.value=params.get('q')??'';"
    "st.value=[...st.options].some(o=>o.value===status)?status:'';"
    "const f=()=>{"
    "const t=q.value.toLowerCase(),s=st.value;"
    "for(const tr of document.querySelectorAll('#ledger tr.run'))"
    "tr.hidden=!((!t||tr.dataset.text.includes(t))&&(!s||tr.dataset.status===s))};"
    "const save=()=>{f();const next=new URLSearchParams();"
    "if(q.value)next.set('q',q.value);if(st.value)next.set('status',st.value);"
    "const u=new URL(location.href);u.search=next.toString();"
    "history.replaceState(null,'',u)};"
    "f();q.oninput=save;st.onchange=save}"
    "addEventListener('beforeprint',()=>"
    "document.querySelectorAll('details').forEach(d=>d.open=true));"
)
"""The page's only script: the theme button, the ledger filter, which the URL
keeps as `q` and `status`, and opening every `<details>` before printing."""


def _decision(summary: Summary) -> str:
    """Return the decision block of `summary` in two columns: at the left the
    stamp and the gates by tier, at the right the verdict sentence, with the critical
    findings and the tail stalls under it, and a link to the run index. With a verdict
    the sentence is `The plan <verb>:` and its `criteria_count`. Without one it counts
    the campaign rows by the verdict of each on its own plan, or reads `No plan, so
    no criteria were judged` when `summary` holds no campaign row."""
    css, meaning = STAMPS[summary.classification]
    stamp = (
        f'<div class="stamp {css}"><small>Evidence class</small>'
        f"<b>{escape(summary.classification)}</b><p>{escape(meaning)}</p></div>"
    )
    if summary.verdict is not None:
        words = {"pass": "passes", "fail": "fails", "inconclusive": "is inconclusive"}
        head = f"The plan {words[summary.verdict]}: {criteria_count(summary.criteria)}"
    elif summary.campaigns:
        counts = Counter(c.verdict for c in summary.campaigns)
        total = len(summary.campaigns)
        judged = (
            "1 campaign judged on its own plan"
            if total == 1
            else f"{total} campaigns judged on their own plans"
        )
        head = (
            f"No combined plan verdict: {judged}, {counts['fail']} failed, "
            f"{counts['inconclusive']} inconclusive, {counts['pass']} passed"
        )
    else:
        head = "No plan, so no criteria were judged"
    lede = "".join(
        f'<p class="lede">{escape(s)}</p>'
        for s in _status(summary.findings, target_names(summary))
    )
    explore = (
        f'<p class="lede">The <a href="{_RUN_INDEX}">run index</a> opens the page of '
        "each run, with its answers, charts, and caveats, and the compare page.</p>"
    )
    verdict = (
        f'<div class="verdict"><small>Verdict</small><h1>{escape(head)}</h1>'
        f"{lede}{explore}</div>"
    )
    rail = f'{stamp}<h2 id="gates">Acceptance gates</h2>{_gates(summary)}'
    return f'<div class="decision"><aside>{rail}</aside><div>{verdict}</div></div>'


def _status(findings: Sequence[FindingRow], names: dict[str, str]) -> list[str]:
    """Return a sentence naming the first three critical findings, the broken and
    inconclusive promises first, then the others in register order, and how many
    more there are, if any, then one naming the worst tail stall on each
    target."""
    critical = sorted(
        (f for f in findings if f.severity == "critical"),
        key=lambda f: f.kind not in ("promise broken", "promise inconclusive"),
    )
    out = []
    if critical:
        shown = "; ".join(f.title for f in critical[:3])
        if len(critical) > 3:
            shown += f"; and {len(critical) - 3} more"
        out.append(f"Critical: {shown}. Read the issues register before any number.")
    return out + [
        f"Tail stall on {names.get(f.target or '', f.target)}: {f.detail}."
        for f in findings
        if f.kind == "tail stall"
    ]


def _gates(summary: Summary) -> str:
    """Return the gates by tier, each with its state glyph and word, its count,
    and what missed, then in one line the gates with nothing to judge. The
    Execution tier ends with a note when a plan or campaign is absent."""
    cols = []
    for tier, title, question in TIERS:
        mine = [g for g in summary.gates if g.tier == tier]
        items = "".join(
            f'<li><span class="badge {g.state}">{_GATE_GLYPHS[g.state]} '
            f"{escape(g.state)}</span><span>{escape(g.gate)}"
            f"<small>{escape(_count(g))}</small></span></li>"
            for g in mine
            if g.state != "n/a"
        )
        idle = ", ".join(g.gate for g in mine if g.state == "n/a")
        rest = f'<p class="note">Nothing to judge: {escape(idle)}.</p>' if idle else ""
        if tier == "execution" and (notes := report_input_notes(summary)):
            rest += f'<p class="note">{escape(" ".join(notes))}</p>'
        cols.append(
            f'<div class="tier"><h3>{title}</h3><p class="note">{question}</p>'
            f"<ul>{items}</ul>{rest}</div>"
        )
    return f'<div class="gates">{"".join(cols)}</div>'


def _count(g: GateRow) -> str:
    """Return a gate's count in words, as `GateRow.count` gives it, and what missed."""
    return g.count() + (f", {g.detail}" if g.detail else "")


def _issues(summary: Summary, link: Callable[[FindingRow], str]) -> str:
    """Return the issues register: one card per finding, most severe first, with
    its severity, title, worst item, consequence, a link to its evidence, and
    every item behind a toggle. `link` gives the href of a finding's evidence."""
    if not summary.findings:
        return '<p class="answer">No issues found.</p>'
    cards = []
    fix = _not_set(summary)
    for f in summary.findings:
        css, glyph = _SEVERITY[f.severity]
        items = "".join(f"<li>{escape(fix(s))}</li>" for s in f.scopes)
        toggle = "1 item" if f.count == 1 else f"All {f.count} items"
        cards.append(
            f'<article class="issue {css}"><header><span class="badge {css}">'
            f"{glyph} {escape(f.severity)}</span><b>{escape(fix(f.title))}</b></header>"
            f'<p class="detail">{escape(fix(f.detail))}</p>'
            f"<p>{escape(f.consequence)} "
            f'<a href="{link(f)}">Read the evidence</a>.</p>'
            f"<details><summary>{toggle}</summary>"
            f"<ul>{items}</ul></details></article>"
        )
    return "".join(cards)


def _provenance(summary: Summary) -> str:
    """Return the builds that wrote the records, by `source_digest`, and the
    commands that rebuild the report and rerun a workload."""
    builds = Counter(
        (r.tool_version, r.source_digest or "-", r.bundle_digest or "-")
        for r in summary.runs
    )
    sources = "RECORDS... [--plan PLAN]"
    if summary.run_names:
        sources = " ".join(f"--run {name}=PATH..." for name in summary.run_names)
    if summary.xchecks:
        sources += " --xcheck FILE..."
    rows = "".join(
        f"<tr><td>{escape(v)}</td><td><code>{escape(s)}</code></td>"
        f"<td><code>{escape(b)}</code></td><td>{n}</td></tr>"
        for (v, s, b), n in sorted(builds.items())
    )
    return (
        "<table><thead><tr><th>version</th><th>source_digest</th>"
        "<th>bundle_digest</th><th>records</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        '<p class="note">Name a build by its source_digest, never by its version, '
        "which every development build shares.</p>"
        f"<pre>prism report {escape(sources)} [--label TARGET=NAME]... "
        "--out DIR\nprism describe SCENARIO --doc</pre>"
        '<p class="note">The first command rebuilds this page and summary.json from '
        "the same records. The second prints what a workload measures and its params. "
        "csv/runs.csv lists each record's run_id, job_id, and target.</p>"
    )


def _tools(summary: Summary) -> str | None:
    """A row per `tools` row: its target, tool, version, path, the first 12 hex
    digits of its sha256, its hosts, and the first 8 of its `tools_digest`, `-`
    for a fact the node could not read."""
    if not summary.tools:
        return None
    rows = [
        [
            t.target_label,
            t.name,
            t.version or "-",
            t.path or "-",
            (t.sha256 or "-")[:12],
            str(t.hosts),
            t.tools_digest[:8],
        ]
        for t in summary.tools
    ]
    headers = ["target", "tool", "version", "path", "sha256", "hosts", "tools_digest"]
    return table(headers, rows) + (
        '<p class="note">Nodes that share a tools_digest ran the same tool binaries '
        "and C library. A mixed toolchain finding names each tool that differed "
        "within one workload.</p>"
    )


def _clients(summary: Summary) -> str | None:
    """A row per `clients` row: its target, kernel, each module with its version
    and srcversion, and its hosts, `-` for a file the node could not read."""
    if not summary.clients:
        return None
    rows = [
        [
            c.target_label,
            c.kernel or "-",
            "; ".join(
                f"{name} {m.version or '-'}, {m.srcversion or '-'}"
                for name, m in c.modules.items()
            )
            or "-",
            str(c.hosts),
        ]
        for c in summary.clients
    ]
    headers = ["target", "kernel", "modules: version, srcversion", "hosts"]
    return table(headers, rows) + (
        '<p class="note">An in-tree module has no version file and a built-in one '
        "no srcversion file, so the kernel release names such a client. A client "
        "drift issue names each fact that differed between hosts.</p>"
    )


def _disclosure(disclosure: Disclosure) -> str:
    """Return the rows of `disclosure`."""
    rows = [[name, value] for name, value in text_rows(disclosure)]
    return table(["field", "value"], rows)


_PROFILE_PARAMS: dict[str, tuple[str, Callable[[], Mapping[str, Profile]]]] = {
    "tree_profile": ("tree", tree_profiles),
    "think_profile": ("think", think_profiles),
    "mix": ("mix", mix_profiles),
    "record_sizes": ("record", record_profiles),
}
"""The params whose value can name a profile, with its kind and the profiles of
that kind this build installs."""


def _inputs(summary: Summary) -> str | None:
    """A row per profile that some record's params name as `<name>@<version>`,
    the form a param takes once it resolves a profile, sorted by name: its kind,
    each source at its revision, and their licenses, or `not installed in this
    build` for a profile this build lacks."""
    named = sorted(
        {
            (value, param)
            for r in summary.runs
            for param in _PROFILE_PARAMS
            if isinstance(value := r.params.get(param), str) and "@" in value
        }
    )
    if not named:
        return None
    rows = []
    for value, param in named:
        kind, installed = _PROFILE_PARAMS[param]
        profile = installed().get(value)
        if profile is None:
            rows.append([value, kind, "not installed in this build", "-"])
            continue
        sources = [f"{s.title} at {s.revision[:8]}" for s in profile.sources]
        licenses = [s.license for s in profile.sources]
        rows.append([value, kind, ", ".join(sources), ", ".join(licenses)])
    return table(["profile", "kind", "sources", "license"], rows) + (
        '<p class="note">A profile holds only quantiles and counts of its public '
        "sources. docs/agent-profiles.md describes each kind, and the NOTICE.md "
        "file beside the installed profiles credits each source.</p>"
    )


def _criteria(summary: Summary) -> str | None:
    """Return one row per criterion result, in the `criterion_cells` that
    `prism report` prints, then the verdict badge and the reason."""
    if not summary.criteria:
        return None
    scenarios = job_scenarios(summary)
    targets = several_targets(summary.criteria)
    rows = [
        [
            *criterion_cells(c, scenarios.get(c.job), targets),
            _badge(c.verdict),
            c.reason or "-",
        ]
        for c in summary.criteria
    ]
    return table([*criteria_columns(targets), "verdict", "reason"], rows)


def _loop(summary: Summary) -> str | None:
    """The loop answer line, then one row per `loop_sheet` row: its plane, `-`
    for none, requirement, cell, observed, verdict badge, and reason.
    None when no criterion names a plane."""
    sheet = loop_sheet(summary)
    if not sheet:
        return None
    rows = [
        [
            r.plane,
            r.requirement,
            r.cell,
            r.observed,
            _badge(r.result.verdict),
            r.result.reason or "-",
        ]
        for r in sheet
    ]
    note = f'<p class="note">Loop answer: {summary.verdict} ({LOOP_NOTE}).</p>'
    columns = ["plane", "requirement", "cell", "observed", "verdict", "reason"]
    return note + table(columns, rows)


def _scaling(summary: Summary) -> str | None:
    """One item per `agent_answers` line of each run and agent scenario, as the
    run page gives it, then a table with one row per `agent_cost` row: its
    scenario, targets, phase, ranks and nodes, agents per rank, the step p50
    median of each side, the signed p50 difference with its low and high bounds,
    the p99 difference, the share, the node-local verdict, the state, and the confounds
    followed by the caveats, `-` for an empty value. The placement cell names
    the control's placement when it differs, such as `8r·2n · control 4r·1n`."""
    if not summary.agent_scaling and not summary.agent_cost:
        return None
    runs = dict.fromkeys(
        [c.run_name for c in summary.agent_cost]
        + [a.run_name for a in summary.agent_scaling]
    )
    lines = [
        line
        for run in runs
        for name in sorted(AGENT_SCENARIOS)
        for line in agent_answers(
            name,
            [c for c in summary.agent_cost if c.run_name == run],
            [a for a in summary.agent_scaling if a.run_name == run],
            [s for s in summary.capacity_surface if s.run_name == run],
            summary.cells,
        )
    ]
    items = "".join(f"<li>{escape(line)}</li>" for line in lines)
    cells = {(c.cell, c.phase): c for c in summary.cells if c.direction == "all"}

    def signed(ns: float | None) -> str:
        return "-" if ns is None else signed_duration(ns)

    def median(cell: str | None, phase: str) -> str:
        agg = None if cell is None else cells[cell, phase].latency_p50_ns
        return dur(None if agg is None else agg.median)

    def placement(row: AgentCostRow) -> str:
        shared = f"{row.world_size}r·{row.num_nodes}n"
        control = control_placement(row, cells)
        return f"{shared} · control {control}" if control else shared

    rows = [
        [
            c.scenario,
            c.shared_label,
            c.local_label or "-",
            c.phase,
            placement(c),
            str(c.agents_per_rank),
            median(c.shared_cell, c.phase),
            median(c.local_cell, c.phase),
            "-"
            if c.cost_p50_ns is None
            else f"{signed(c.cost_p50_ns)} [{signed(c.cost_p50_low_ns)}, "
            f"{signed(c.cost_p50_high_ns)}]",
            signed(c.cost_p99_ns),
            "-" if c.cost_share is None else _pct(c.cost_share),
            c.local_verdict or "-",
            c.state,
            ", ".join([*c.confounds, *c.caveats]) or "-",
        ]
        for c in summary.agent_cost
    ]
    headers = ["scenario", "shared", "node-local", "phase", "placement", "agents/rank"]
    headers += [
        "shared p50",
        "node-local p50",
        "difference p50 [low, high]",
        "difference p99",
    ]
    headers += ["share", "local verdict", "state", "confounds"]
    cost = table(headers, rows) if rows else ""
    return f"<ul>{items}</ul>{cost}"


def _lead_map(summary: Summary) -> str | None:
    """Per `lead_map` row, the head line and held line of its `lead_answer`, a
    table with a row per level, each system's median and min to max, and the
    margin as the text report words it, then the row's `text`."""
    parts = []
    for row in summary.lead_map:
        head, held, *_ = lead_answer(row)
        fmt = partial(lead_value_text, row)
        rows = []
        for lvl in row.levels:
            got = {e.system: e.value for e in lvl.entries}
            values = [
                f"{fmt(v.median)} ({fmt(v.min)} to {fmt(v.max)})"
                if (v := got.get(s)) is not None
                else "-"
                for s in row.systems
            ]
            rows.append([str(lvl.level), *values, margin_text(lvl)])
        level = "agents/node" if row.sweep == "agents" else "nodes"
        parts.append(
            f"<p>{escape(head)}</p><p>{escape(held)}</p>"
            f"{table([level, *row.systems, 'lead'], rows)}<p>{escape(row.text)}</p>"
        )
    return "".join(parts) or None


def _semantics(summary: Summary) -> str | None:
    """Return a table with a row per `Property` and a column per target in `runs`
    or `semantics`, in label order. Return None with no `semantics` row. Each cell
    gives the property's promised checks, then its unpromised checks, over every
    record of that target, with a `SEMANTICS_STATES` badge and a count for each
    kind present. It reads `no checks run` on a target without checks, or
    `not checked` for a property without checks on a target that has them. Each
    record's checks, with its node count, follow behind a toggle."""
    if not summary.semantics:
        return None
    fix = _not_set(summary)
    targets_with_checks = {s.target_label for s in summary.semantics}
    targets = sorted(targets_with_checks | {r.target_label for r in summary.runs})
    by_cell: dict[tuple[str, str], list[SemanticsRow]] = {}
    for s in summary.semantics:
        by_cell.setdefault((s.property, s.target_label), []).append(s)
    grid = [
        [
            prop,
            *(
                _semantics_cell(
                    prop, t, by_cell.get((prop, t), []), t in targets_with_checks
                )
                for t in targets
            ),
        ]
        for prop in get_args(Property)
    ]
    rows = [
        [
            s.property,
            s.scenario,
            fix(s.cell_label),
            s.run_id,
            s.target_label,
            str(s.num_nodes),
            "yes" if s.promised else "no",
            f"{s.checked:,}{unjudged_text(s.faults)}",
            f"{s.violations:,}",
            f"{s.timed_out:,}",
            fault_counts(s.faults if s.faults_recorded else None),
            call_misses(s.calls, s.misses) or "-",
            s.example or "-",
        ]
        for s in summary.semantics
    ]
    header = [
        "property",
        "benchmark",
        "cell",
        "record",
        "target",
        "nodes",
        "promised",
        "checked",
        "violations",
        "timed out",
        "storage errors",
        "misses by call",
        "example",
    ]
    return (
        f"{table(['property', *targets], grid)}"
        '<p class="note">Only a promised violation or timeout fails a job.</p>'
        f"<details><summary>Each record's checks</summary>{table(header, rows)}"
        "</details>"
    )


def _hazards(summary: Summary) -> str | None:
    """The `hazard_line` of each target label, as the run pages end their answers,
    when the summary has a hazards row, then the `writeback_line` of each target
    label, then a row per row of the summary's `hazards`: its target, benchmark,
    placement as `<ranks>r·<nodes>n`, phase, kind, repeats, `text`, and the
    witness of its worst repeat. None when the summary has no hazards row and
    no writeback row."""
    if not summary.hazards and not summary.writeback:
        return None
    selected = {r.run_id for r in summary.runs if r.selected}
    checks = [c for c in summary.semantics if c.run_id in selected]
    labels = sorted({r.target_label for r in summary.runs})
    found = [
        hazard_line(
            label,
            [h for h in summary.hazards if h.target_label == label],
            [c for c in checks if c.target_label == label],
        )
        for label in labels
        if summary.hazards
    ]
    found += [
        writeback_line(label, [w for w in summary.writeback if w.target_label == label])
        for label in labels
    ]
    lines = [line for line in found if line is not None]
    rows = [
        [
            h.target_label,
            h.scenario,
            f"{h.world_size}r·{h.num_nodes}n",
            h.phase,
            h.kind.replace("_", " "),
            str(h.repeats),
            h.text,
            (None if h.worst is None else hazard_witness(h.worst)) or "-",
        ]
        for h in summary.hazards
    ]
    header = [
        "target",
        "benchmark",
        "placement",
        "phase",
        "hazard",
        "repeats",
        "worst",
        "witness",
    ]
    items = "".join(f"<li>{escape(line)}</li>" for line in lines)
    return f"<ul>{items}</ul>{table(header, rows) if rows else ''}"


def _xchecks(summary: Summary) -> str | None:
    """A row per cross-check document: its case, filesystem, mode, reference tool,
    verdict badge, result, and the cells it covers, then each document's statistic,
    tool binary, build, and params behind a toggle. A compare row covers each cell
    with an `ok` record that `xcheck_rows_for` matches it to, and the count's
    tooltip names those cells."""
    if not summary.xchecks:
        return None
    rows = [
        [
            x.case,
            x.fs_type,
            x.mode,
            x.reference,
            _xcheck_badge(x),
            x.result + mode_note(x.mode, x.verdict),
            _covers(summary, x),
        ]
        for x in summary.xchecks
    ]
    tools = [
        [
            x.case,
            x.fs_type,
            x.mode,
            x.statistic,
            (x.sha256 or "-")[:12],
            x.license,
            x.origin or "missing",
            x.source_digest or "-",
            ", ".join(f"{k}={v}" for k, v in sorted(x.params.items())) or "-",
            x.file,
        ]
        for x in summary.xchecks
    ]
    header = ["case", "fs", "mode", "reference", "verdict", "result", "covers"]
    details = ["case", "fs", "mode", "statistic", "sha256", "license", "origin"]
    details += ["source_digest", "params", "document"]
    return (
        '<p class="note">Bands are provisional until real storage has been '
        "measured. A control must end out_of_band and an A/A run must pass; neither "
        f"counts as evidence for PRISM.</p>{table(header, rows)}"
        "<details><summary>Each document's tool and build</summary>"
        f"{table(details, tools)}</details>"
    )


_LOST = '<span class="badge crit">✗ lost</span>'
"""The state of a plan cell with a lost attempt."""


def _survivorship(summary: Summary) -> str | None:
    """The tables of `render_campaigns` but the replication: a row per campaign
    with its sbatch directives after the time limit, then per campaign a row per
    plan cell, whose `lost` state reads as a critical badge, then the attempts
    not ok, each reason as code and each job's first row with id `job-<job_id>`,
    and the anchor runs, those two left out without rows. None without a
    campaign."""
    if not summary.campaigns:
        return None
    campaigns = [
        [
            c.name,
            str(c.records),
            str(c.attempts),
            str(c.lost),
            str(c.not_started),
            f"{c.max_job_minutes} min",
            sbatch_cell(c.sbatch),
        ]
        + [
            c.anchor_state
            if c.anchor_drift is None
            else (
                ("at least " if c.anchor_drift_lower_bound else "")
                + f"{c.anchor_drift:.2f}x {c.anchor_state}"
            )
        ]
        + [str(c.outside_window), _badge(c.verdict)]
        for c in summary.campaigns
    ]
    header = ["campaign", "records", "attempts", "lost", "not started", "time limit"]
    parts = [table([*header, "sbatch", "anchors", "outside", "verdict"], campaigns)]
    header = ["cell", "benchmark", "ranks", "planned", "attempts", "ok", "failed"]
    header += [
        "skipped",
        "lost",
        "cancelled",
        "not started",
        "in flight",
        "incomplete",
        "state",
    ]
    for c in summary.campaigns:
        cells = [
            [r.cell_label, r.scenario, str(r.ranks)]
            + [str(r.planned), str(r.attempts), str(r.ok), str(r.failed)]
            + [str(r.skipped), str(r.lost), str(r.cancelled), str(r.not_started)]
            + [str(r.in_flight), str(r.incomplete)]
            + [Markup(_LOST) if r.state == "lost" else r.state]
            for r in summary.survivorship
            if r.campaign == c.name
        ]
        parts.append(f"<h3>Survivorship of {escape(c.name)}</h3>")
        parts.append(table(header, cells))
    not_ok = [a for a in summary.attempts if a.outcome != "ok"]
    attempts = [
        [
            a.campaign,
            a.job,
            a.job_id,
            str(a.attempt),
            a.outcome,
            "-" if a.reason is None else Markup(f"<code>{escape(a.reason)}</code>"),
        ]
        for a in not_ok
    ]
    if attempts:
        parts.append("<h3>Attempts not ok</h3>")
        header = ["campaign", "job", "job_id", "attempt", "outcome", "reason"]
        seen: set[str] = set()
        row_ids = []
        for a in not_ok:
            row_ids.append(None if a.job_id in seen else f"job-{a.job_id}")
            seen.add(a.job_id)
        parts.append(table(header, attempts, row_ids=row_ids))
    anchors = [
        [a.campaign, a.at, a.run_id or "-", a.status or "-"]
        + ["-" if a.ops_per_s is None else format_op_rate(a.ops_per_s, "ops/s")]
        + [latency_text(a.latency_p50_ns, a.latency_open_from_ns)]
        for a in summary.anchors
    ]
    if anchors:
        parts.append("<h3>Anchors</h3>")
        parts.append(
            table(["campaign", "at", "run_id", "status", "rate", "p50"], anchors)
        )
    return "".join(parts)


def _replication(summary: Summary) -> str | None:
    """A row per `replication` row: its cell, phase, metric, the cells that
    `replication_cells` gives, a badge of its state, and its reason."""
    if not summary.replication:
        return None
    rows = []
    for r in summary.replication:
        css = _REPLICATION.get(r.state, "gray")
        badge = Markup(f'<span class="badge {css}">{r.state}</span>')
        cells = [r.cell_label, r.phase, r.metric, *replication_cells(r)]
        rows.append([*cells, badge, r.reason or "-"])
    header = ["cell", "phase", "metric", *(c.name for c in summary.campaigns)]
    return table([*header, "ratio", "band", "pooled", "state", "reason"], rows)


_REPLICATION: dict[ReplicationState, str] = {"replicated": "good", "differs": "warn"}
"""The badge class of the judged states of a `replication` row. Every other
state reads gray."""


def _covers(summary: Summary, x: XcheckRow) -> str | Markup:
    """Return the count of the cells that the compare row `x` covers with an `ok`
    record, titled with their names, or `-` for a control or A/A row."""
    if x.mode != "compare":
        return "-"
    cells = sorted(
        {
            r.cell
            for r in summary.runs
            if r.status == "ok"
            and xcheck_rows_for(
                r.scenario,
                r.scenario_version,
                r.params,
                r.world_size,
                r.num_nodes,
                r.fs_type,
                r.source_digest,
                [x],
            )
        }
    )
    title = escape(", ".join(cells))
    return Markup(f'<span title="{title}">{len(cells)}</span>')


_XCHECK_BADGES: dict[XcheckVerdict, tuple[str, str]] = {
    "pass": ("pass", "✓"),
    "out_of_band": ("fail", "✗"),
    "inconclusive": ("inconclusive", "?"),
    "below_floor": ("warn", "~"),
    "not_run": ("na", "–"),
}
"""The badge class and glyph of each verdict of a compare row."""


def _xcheck_badge(x: XcheckRow) -> Markup:
    """Return the verdict badge of `x`. A control or A/A row's class and glyph say
    whether it ended as its mode expects, and its words keep the verdict."""
    css, glyph = _XCHECK_BADGES[x.verdict]
    if x.mode != "compare":
        css, glyph = ("pass", "✓") if as_expected(x.mode, x.verdict) else ("fail", "✗")
    return Markup(f'<span class="badge {css}">{glyph} {x.verdict}</span>')


SEMANTICS_STATES: tuple[tuple[CheckState, str, str], ...] = (
    ("held", "held", "good"),
    ("held", "held, not promised", "gray"),
    ("info", "timed out, not promised", "warn"),
    ("info", "violated, not promised", "warn"),
    ("inconclusive", "timed out, promised", "crit"),
    ("broken", "violated, promised", "crit"),
    ("unchecked", "not checked", "none"),
)
"""The states of the promised or the unpromised checks of one property on one target,
from least to most severe, then not checked: its `CheckState`, whose glyph in
`CHECK_GLYPHS`, the table the graphs page also reads, leads the badge, its words, and
the badge's class, so no state relies on color. Only states 4 and 5 fail a run. A
held state whose checks judged events only in records on one host reads
`held on one host`, as `_state_badge` words it."""


def semantics_state(checks: Sequence[SemanticsRow]) -> int:
    """Return the index into `SEMANTICS_STATES` of one property on one target over
    its `checks`, by `check_state`. The promised checks' violation or timeout comes
    first, as either fails the run, then the state of every check, so checks that
    observed nothing, or no checks, read 6, not checked. Raises nothing."""
    promised = [s for s in checks if s.promised]
    state = check_state(promised)
    if state == "violated":
        return 5
    if state == "timed out":
        return 4
    state = check_state(checks)
    if state == "held":
        return 0 if promised else 1
    return {"violated": 3, "timed out": 2, "not checked": 6}[state]


def _state_badge(prop: str, target: str, checks: Sequence[SemanticsRow]) -> Markup:
    """Return the badge of `prop` on `target` over `checks`: the words and class of
    its `SEMANTICS_STATES` state, and a title with the counts summed over them,
    as `CheckCounts.text` words their `check_counts` when some count their
    calls. A held property whose checks judged events only in records on one host
    reads `held on one host`, since ranks on one host share one client and every
    property is between clients."""
    state, words, css = SEMANTICS_STATES[semantics_state(checks)]
    if state == "held" and one_host((s.hosts, s.checked) for s in checks):
        words = words.replace("held", "held on one host", 1)
    if not checks:
        title = f"{prop} on {target}: not checked"
    else:
        split = check_counts(checks)
        counts = split.text()
        if not split.calls:
            counts = f"{split.violations} violations in {split.checked} checks"
        title = f"{prop} on {target}: {counts}"
        if timed_out := sum(s.timed_out for s in checks):
            title += f", {timed_out} timed out"
        faults: Counter[str] = Counter()
        for s in checks:
            faults.update(s.faults)
        title += unjudged_text(faults)
        if (errors := fault_counts(faults)) != "none":
            title += f", storage errors {errors}"
    badge = f"{CHECK_GLYPHS[state]} {words}"
    return Markup(f'<span class="badge {css}" title="{escape(title)}">{badge}</span>')


def _semantics_cell(
    prop: str, target: str, checks: Sequence[SemanticsRow], target_has_checks: bool
) -> Markup:
    """Return the cell of `prop` on `target`, with the badge and count of each
    kind of check present, promised first, or one badge when there are no checks."""
    if not target_has_checks:
        title = escape(f"{prop} on {target}: no checks run")
        glyph = CHECK_GLYPHS["unchecked"]
        return Markup(
            f'<span class="badge none" title="{title}">{glyph} no checks run</span>'
        )
    if not checks:
        return _state_badge(prop, target, checks)
    parts = []
    for promised, kind in ((True, "promised"), (False, "unpromised")):
        group = [s for s in checks if s.promised == promised]
        if not group:
            continue
        split = check_counts(group)
        count = (
            f"{kind} checks: {split.text()}"
            if split.calls
            else f"{split.text()} {kind} checks violated"
        )
        parts.append(f"{_state_badge(prop, target, group)} {escape(count)}")
    return Markup("<br>".join(parts))


def _backend(summary: Summary) -> str | None:
    """Return each phase with `server_observed_bytes`, 0 included, its ratio to
    the phase's bytes, and a check of `✗ over-report` when its `over_report` is
    true, `✓` when false, and `-` when null, as on a phase whose backend need not
    see every byte it counts. A phase that moved bytes the backend saw none of
    reads ratio `inf`."""
    checks = {True: "✗ over-report", False: "✓", None: "-"}
    rows = [
        [
            p.scenario,
            p.phase,
            p.target_label,
            f"{p.bytes:,}",
            f"{seen:,}",
            f"{p.bytes / seen:.2f}" if seen else ("inf" if p.bytes else "-"),
            checks[p.over_report],
        ]
        for p in summary.phases
        if (seen := p.server_observed_bytes) is not None
    ]
    if not rows:
        return None
    columns = ["scenario", "phase", "target", "bytes", "backend", "ratio", "check"]
    return table(columns, rows)


def record_words(row: RunRow) -> tuple[str, str]:
    """Return the ledger's status and the outcome of a record that did not count."""
    if row.wrong_work is not None:
        return "wrong work", f"not counted, {row.wrong_work}"
    status = row.status if row.selected else "superseded"
    if row.status == "ok":
        return status, "" if row.selected else "superseded, not counted"
    kind = row.error_kind.value if row.error_kind else "error"
    return status, f"{kind}: {row.error_message}"


def _placement(nodes: int, ranks: int) -> str:
    """Return a record's placement as `2 nodes × 4 ranks/node (8 total)` for
    an even split across one or more nodes, or `2 nodes, 3 ranks` otherwise."""
    node_count = f"{nodes:,} {'node' if nodes == 1 else 'nodes'}"
    if nodes >= 1 and ranks % nodes == 0:
        per_node = ranks // nodes
        rank_unit = "rank" if per_node == 1 else "ranks"
        return f"{node_count} × {per_node:,} {rank_unit}/node ({ranks:,} total)"
    rank_unit = "rank" if ranks == 1 else "ranks"
    return f"{node_count}, {ranks:,} {rank_unit}"


def _ledger(summary: Summary) -> str | None:
    """Return the evidence ledger: one row per record, with its status, workload,
    target, placement, repeat, start, wall, and outcome, and for an `ok` record its
    phases behind a toggle, each phase's ranks behind another. The outcome of a
    record whose `teardown` is `pending` or `failed` ends in `teardown pending` or
    `teardown failed`. A filter box and a status menu narrow the rows when the
    script runs. Above `_MAX_RANKS` ranks a phase points to csv/ranks.csv instead."""
    if not summary.runs:
        return None
    names = target_names(summary)
    fix = _not_set(summary)
    phases: dict[str, list[PhaseRow]] = {}
    for p in summary.phases:
        if p.direction == "all":
            phases.setdefault(p.run_id, []).append(p)
    ranks: dict[tuple[object, ...], list[RankRow]] = {}
    for rank in summary.ranks:
        ranks.setdefault(_phase_of(rank), []).append(rank)
    rows = []
    for r in summary.runs:
        status, words = record_words(r)
        mine = phases.get(r.run_id, [])
        name = fix(r.cell_label.removesuffix(f" {r.target_label}"))
        wall = (r.finished_at - r.started_at).total_seconds()
        if r.wrong_work is not None:
            outcome = escape(words)
        elif r.status == "ok":
            outcome = (
                _phase_table(mine, ranks, r)
                if mine
                else words or f"{status}, not counted"
            )
        else:
            outcome = f'<span class="err">{escape(words)}</span>'
        if r.teardown in ("pending", "failed"):
            outcome += f"<br><small>teardown {r.teardown}</small>"
        text = " ".join([name, r.target_label, r.run_id, r.job_id or "", status])
        rid = escape(r.run_id)
        if link := job_link(r.run_id, r.scenario):
            job = f'<small><a href="explorer/{escape(link)}">{rid}</a></small>'
        else:
            job = (
                f"<small>{rid}</small>"
                "<br><small>no job page: run id not in the new_run_id form</small>"
            )
        rows.append(
            f'<tr class="run" data-status="{status}" data-text="{escape(text.lower())}">'
            f'<td><span class="badge {_STATUS[status]}">{status}</span></td>'
            f"<td>{escape(name)}<br>{job}</td>"
            f"<td>{escape(names[r.target_label])}</td>"
            f"<td>{_placement(r.num_nodes, r.world_size)}</td>"
            f"<td>{'-' if not mine else mine[0].repeat}</td>"
            f"<td>{r.started_at:%m-%d %H:%M:%S}</td><td>{wall:,.1f} s</td>"
            f"<td>{outcome}</td></tr>"
        )
    menu = "".join(
        f'<option value="{v}">{v or "every status"}</option>'
        for v in ("", "ok", "failed", "skipped", "superseded", "wrong work")
    )
    filters = (
        '<div class="filters" id="ledger-f" hidden>'
        '<input id="ledger-q" type="search" placeholder="Filter by workload, target, '
        'run id, or job id" aria-label="Filter the ledger">'
        f'<select id="ledger-s" aria-label="Status">{menu}</select></div>'
    )
    head = ["status", "workload and run id", "target", "placement", "repeat"]
    head += ["started (UTC)", "wall", "outcome"]
    cols = "".join(f"<th>{h}</th>" for h in head)
    note = (
        f"{len(summary.runs)} records. A superseded record shares its job_id and "
        "target with a later record, which counts instead. A wrong work record "
        "holds a plan job's job_id but ran other work or other targets, so it counts for no job. "
        "Wall is the record's "
        "whole run, setup and teardown included."
    )
    return (
        f'<p class="note">{escape(note)}</p>{filters}<table id="ledger">'
        f"<thead><tr>{cols}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _not_set(summary: Summary) -> Callable[[str], str]:
    """Return a function that rewrites `<param>=null` in a text, for each param
    that some record leaves unset, as `<param>=not set`, the run page's word for
    an unset param. The cell labels of summary.json and the CSVs keep JSON's
    `null`."""
    keys = sorted({k for r in summary.runs for k, v in r.params.items() if v is None})
    if not keys:
        return lambda text: text
    unset = re.compile(rf"(?<![\w.])({'|'.join(map(re.escape, keys))})=null\b")
    return lambda text: unset.sub(rf"\1={NOT_SET}", text)


_STATUS = {
    "ok": "ok",
    "failed": "fail",
    "skipped": "warn",
    "superseded": "na",
    "wrong work": "fail",
}
"""The badge class of each ledger status."""


def _phase_table(
    phases: Sequence[PhaseRow],
    ranks: dict[tuple[object, ...], list[RankRow]],
    record: RunRow,
) -> str:
    """Return the phases of `record` behind a toggle: rate, in the unit of the op
    its `workload` names, latency, timing, caveats, and the ops that raised by
    errno, and each phase's ranks behind its own toggle."""
    rows = []
    for p in phases:
        mine = ranks.get(_phase_of(p), [])
        if len(mine) > _MAX_RANKS:
            drill = f"{len(mine)} ranks, see csv/ranks.csv"
        else:
            rank_rows = [
                [
                    str(k.rank),
                    k.host or f"node {k.node}",
                    dur(k.duration_ns),
                    f"{k.ops:,}",
                    f"{k.bytes:,}",
                    f"{k.load_ratio:.2f}",
                ]
                for k in mine
            ]
            header = ["rank", "host", "duration", "ops", "bytes", "load_ratio"]
            drill = (
                f"<details><summary>{len(mine)} ranks</summary>"
                f"{table(header, rank_rows)}</details>"
            )
        rows.append(
            [
                p.phase,
                rate_text(
                    p,
                    getattr(p, judging(p)),
                    op_meaning(
                        [
                            (
                                p.phase,
                                record.workload
                                if record.scenario == p.scenario
                                else None,
                            )
                        ]
                    ),
                ),
                latency_text(p.latency_p50_ns, p.latency_open_from_ns),
                latency_text(p.latency_p99_ns, p.latency_open_from_ns),
                p.timing_quality,
                ", ".join(p.caveats) or "-",
                ", ".join(f"{k} {v:,}" for k, v in (p.errno_counts or {}).items())
                or "-",
                Markup(drill),
            ]
        )
    header = ["phase", "rate", "p50", "p99", "timing", "caveats", "raised", "ranks"]
    n = len(phases) - 1
    more = f", {n} more {'phase' if n == 1 else 'phases'}" if n else ""
    first = f"{rows[0][0]} {rows[0][1]}, p50 {rows[0][2]}{more}"
    return f"<details><summary>{escape(first)}</summary>{table(header, rows)}</details>"


def _phase_of(
    r: PhaseRow | RankRow,
) -> tuple[object, ...]:
    """Return the key of the phase a `phases` or `ranks` row belongs to."""
    return (r.run_id, r.phase, r.role, r.pass_, tuple(r.sweep_nodes or ()))


def _badge(verdict: str) -> Markup:
    return Markup(f'<span class="badge {verdict}">{BADGES[verdict]}</span>')


def table(
    headers: Sequence[str],
    rows: Iterable[Sequence[str]],
    *,
    row_ids: Sequence[str | None] | None = None,
) -> str:
    """Return an HTML `<table>` of `rows` under `headers`, every cell escaped but a
    `Markup` one. When given, `row_ids` gives one id per row, None for no id."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = []
    for i, row in enumerate(rows):
        row_id = None if row_ids is None else row_ids[i]
        attr = "" if row_id is None else f' id="{escape(row_id)}"'
        body.append(
            f"<tr{attr}>" + "".join(f"<td>{_cell(c)}</td>" for c in row) + "</tr>"
        )
    return (
        f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


class Markup(str):
    """HTML that `table` inserts as is, such as a verdict badge."""


def _cell(c: str) -> str:
    return c if isinstance(c, Markup) else escape(c)
