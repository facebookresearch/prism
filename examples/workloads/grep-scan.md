Benchmark how fast a coding agent can search a source tree, the way `grep -r` does.
Each rank has its own tree of 20 directories with 50 files of 16 KiB in each. The
search lists every directory, stats every entry, and then reads every file whole.
Measure the listing and the reading separately.

Name: agent.grep_scan
