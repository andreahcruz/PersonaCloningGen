# Checkpoint inventory

One fresh trajectory. The cosine schedule ran for the full 644 steps. Host RAM stopped the process at steps 25, 171, 265, 349, 480, and 644. Each resume kept the optimizer, scheduler, and RNG state. The step-644 launch hit the RAM floor on the final update, after the checkpoint had been written. `adapter/final` is a copy of that snapshot.

| Step | Role | SHA-256 |
| --- | --- | --- |
| 100 | Screen | `1e7aa0a06f55071276082308d94dd4aa540d7d03f7a774283848c138865fb9a6` |
| 200 | Screen | `56fff150eb9a4c6199444a32742ab37059c8ec09a7a079082142abb766918d7c` |
| 215 | End of epoch 1 | `8119447a1830261985e58956f8c37d11752094b4ee2c883e477eedd4947ae7f0` |
| 300 | Screen | `d6c48bc23539bfeab5b124611828a1a64e51e858d17551c80bad33879d6b9e86` |
| 400 | Screen | `b424b54cd638b63a2ed9fd751c628f2145c30bc46a923d07b3f886581a4c1b52` |
| 429 | End of epoch 2; screen choice | `bf5e7cc31760da17dbb1b09a47611a2a6eb369d42ff45eebbe96c80f8adc6d26` |
| 500 | Best eight-prompt combined score | `f5cf11adeca0ed8944e3d18ea6ff652012ac2f1f4488922491de2cfba4ce8fcc` |
| 600 | Screen | `5301da17999fb7b5d8ee388a1f70fb2fa7c09bf731e4679e3627b4666e50a6b5` |
| 644 | End of epoch 3 | `836bd8da4814f1f98b5add00676caecd91e76062b497d6163d7957fde58dfa38` |

Checkpoint 250 was not modified: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The one-epoch adapter was not modified.
