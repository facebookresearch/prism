Benchmark the directory a training job fills at each checkpoint step. At each of 10
steps, each rank writes one 64 MiB file and 100 small log files of 4 KiB into the
same directory. Every file is fsynced and closed. Measure the large files and the
small logs separately.

Name: workflow.mixed_dir
