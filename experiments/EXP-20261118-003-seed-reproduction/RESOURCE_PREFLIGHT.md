# Resource preflight

Checked immediately before the seed-43 launch.

| Resource | Reading |
| --- | ---: |
| GPU | NVIDIA GeForce RTX 5070 Ti |
| Dedicated free | 15,767,437,312 bytes of 17,094,475,776 |
| Host RAM available | 9,398,800,384 bytes |
| Disk free on the project volume | 3,131,752,448 bytes |

No training process was using the GPU. Desktop and browser processes were left running. The launch gates are 8 GiB dedicated free and 6 GiB host RAM. Both passed.

A full checkpoint from the previous blog run is about 272 MB. This run keeps two trainer checkpoints and one final adapter snapshot. The long-document probe from the November 18 blog run already passed on this machine for a 13,494-token article, so a new one-step probe was not repeated.

The memory callback releases CUDA cache only at an optimizer-step log, using the same dedicated-free and host-RAM rules as the November 18 trainers. A host-RAM stop saves the optimizer, scheduler, and RNG, and the outer loop resumes that checkpoint on the same 250-step horizon.
