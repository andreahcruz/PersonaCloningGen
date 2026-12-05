# Resource report

The Qwen smoke call used the already installed Ollama tag `qwen2.5:14b`. GPU memory moved from 2,986 MiB to 12,126 MiB of 16,303 MiB. The two extraction configurations then ran on that same process and finished in about 70 seconds. No second model was loaded. No weight file was downloaded. C: stayed near 6.5 GB free.

The RAFT sample and the AuthorMix reading used the CPU. No training job was started.
