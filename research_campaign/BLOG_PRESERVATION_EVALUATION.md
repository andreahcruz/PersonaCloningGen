# Blog preservation

Three fresh conventional development titles, historical instruction, temperature 0.7, top-p 0.9, repetition penalty 1.15. Style distance uses the train-blog profile from EXP-20261201-001. Lower is closer to that profile. The gate was a mean no worse than pass 2 by 0.05.

| Adapter | blog-11 | blog-14 | blog-16 | Mean | Minus pass 2 |
|---|---:|---:|---:|---:|---:|
| Pass 2 | 0.536 | 0.551 | 0.514 | 0.534 | 0 |
| Preservation, 40 steps | 0.433 | 0.471 | 0.658 | 0.521 | -0.013 |
| Authentic, 200 steps | 0.505 | 1.219 | 0.833 | 0.852 | +0.318 |
| Synthetic, 40 steps | 0.541 | 0.436 | 0.839 | 0.605 | +0.072 |

The authentic candidate misses the gate. Its weekly-roundup draft is 161 tokens and style 1.219, against pass 2 at 1,024 tokens and 0.551. The preservation probe's mean stays inside the gate, and one of its three blogs is worse by 0.144 and hits the 1,024-token ceiling. The synthetic probe's mean is 0.072 worse, outside the gate, because the lost-generation draft moves by 0.325.

Two of the three pass-2 blogs also hit the 1,024 ceiling used for this panel. That ceiling is an evaluation limit, not the application's 4,096-token total. A ceiling hit is not a finished article.
