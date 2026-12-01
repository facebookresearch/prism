# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/scrub_records.py` over records with drawn host names, paths, and IPv4
addresses: a second scrub, of all records or of one, changes nothing, every
number and list length stays, no drawn name that a record holds is left, and one
name gets the same placeholder in every record. The unit suite draws 10 sets of
records (`unit_examples`), and a larger hypothesis profile its own count."""

import json
import string
from typing import Any

from hypothesis import assume, given
from hypothesis import strategies as st
from scrub_records import scrub
from support.examples import unit_examples
from support.records import make_phase, make_record


def record(
    run_id: str, hosts: list[str], path: str, peers: list[str]
) -> dict[str, Any]:
    """A record of one rank per host of `hosts` on an NFS export at `path`,
    whose params and error name a host, the path, and the addresses `peers`."""
    phase = make_phase([(n, 10**9, 4096, 1) for n in range(len(hosts))])
    doc: dict[str, Any] = make_record(
        phase,
        run_id=run_id,
        params={"tag": f"{path}/{hosts[0]}.log", "peers": peers},
        path=path,
        fs_type="nfs",
    ).model_dump(mode="json", by_alias=True)
    doc["ranks"] |= {"nodes": sorted(hosts), "node_hosts": hosts}
    doc["target"] |= {"mount_source": f"filer:{path}", "mount_options": {}}
    doc["tool"] |= {"python": f"{path}/venv/bin/python", "platform": "Linux-6.9-x86"}
    return doc


# The scrub fails closed on an original that any text holds after the renames, so
# no drawn host or last path component is part of a record's own strings or of a
# placeholder, as `h` is of `/mnt/a/host-00.log`.
BASE = record("r", ["n17"], "/scratch/c1", ["10.0.0.1"])
VOCABULARY = json.dumps(BASE) + json.dumps(scrub([BASE]))
LOWER = string.ascii_lowercase
COMPONENT = LOWER + string.digits + "_"
HOSTS = st.builds(
    "{}{}".format,
    st.text(LOWER, min_size=1, max_size=8),
    st.text(string.digits, max_size=3),
).filter(lambda h: h not in VOCABULARY)
LAST = st.text(COMPONENT, min_size=1, max_size=6).filter(lambda c: c not in VOCABULARY)
PATHS = st.builds(
    "/{}{}/{}".format,
    st.text(LOWER, min_size=1, max_size=6),
    st.lists(st.text(COMPONENT, min_size=1, max_size=6), max_size=2).map(
        lambda parts: "".join(f"/{p}" for p in parts)
    ),
    LAST,
)
ADDRESSES = st.ip_addresses(network="10.0.0.0/8").map(str)


def shape(value: Any) -> Any:
    """`value` with every string, map key included, left out."""
    if isinstance(value, dict):
        return [shape(v) for v in value.values()]
    if isinstance(value, list):
        return [shape(v) for v in value]
    return None if isinstance(value, str) else value


@unit_examples(10)
@given(st.data())
def test_scrub_properties(data: st.DataObject) -> None:
    hosts = data.draw(st.lists(HOSTS, min_size=1, max_size=4, unique=True))
    peers = data.draw(st.lists(ADDRESSES, min_size=1, max_size=4, unique=True))
    jobs = data.draw(
        st.lists(
            st.tuples(
                st.lists(st.sampled_from(hosts), min_size=1, max_size=3, unique=True),
                PATHS,
                st.lists(st.sampled_from(peers), min_size=1, max_size=3, unique=True),
            ),
            min_size=1,
            max_size=3,
        )
    )
    paths = {path for _, path, _ in jobs}
    # Two paths with one last component would merge into one /mnt path, and the
    # scrub refuses them.
    assume(len({p.rpartition("/")[2] for p in paths}) == len(paths))
    assume(not any(h in p for h in hosts for p in paths))
    records = [record(f"r{i}", *job) for i, job in enumerate(jobs)]

    out = scrub(records)

    assert scrub(out) == out
    assert [scrub([r]) for r in out] == [[r] for r in out]
    assert shape(out) == shape(records)
    text = json.dumps(out)
    # A drawn host that no record names can be a run id, such as `r0`.
    used = {name for names, _, addresses in jobs for name in [*names, *addresses]}
    assert not [name for name in [*used, *paths] if name in text]
    renamed: dict[str, set[str]] = {}
    for before, after in zip(records, out):
        pairs = [
            *zip(before["ranks"]["node_hosts"], after["ranks"]["node_hosts"]),
            *zip(before["params"]["peers"], after["params"]["peers"]),
        ]
        for original, placeholder in pairs:
            renamed.setdefault(original, set()).add(placeholder)
    assert all(len(p) == 1 for p in renamed.values())
    assert len({p for (p,) in renamed.values()}) == len(renamed)
