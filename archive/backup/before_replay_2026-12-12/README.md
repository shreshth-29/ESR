Copies of the Gemma training results as they were at commit ba71c48 (12 Dec 2026, 00:09 New York time),
before a notebook replayed older runs and wrote over some of them.

Each tag has five files: responses, judge labels, judge summary, training log, run summary.
The responses and the judge labels in this folder belong together.

Overwritten in runs/ since then: imitate, imitate_s1, rl_s1.
This folder is outside runs/ on purpose, so no stage picks it up.
The same state can also be checked out from git at commit ba71c48.
