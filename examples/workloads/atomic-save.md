Benchmark saving a file the crash-safe way. Each rank saves its own 1 MiB state file
100 times. Each save writes the whole file to a temp file next to it, fsyncs it,
closes it, and renames it over the old file.

Name: workflow.atomic_save
