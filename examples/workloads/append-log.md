Benchmark an agent's event log. Each rank keeps one log file open for appending and
adds 10,000 records of 512 bytes, one at a time. Every record is fsynced before the
next one is written, so a crash loses nothing.

Name: agent.append_log
