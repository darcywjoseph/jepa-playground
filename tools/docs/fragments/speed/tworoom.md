## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `7131919`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 132,000 | 2,360 |
| 16 | 207,000 | 2,420 |
| 256 | 209,000 | 2,410 |

Measure it on your machine:

```bash
jepa-playground bench-env tworoom
```
