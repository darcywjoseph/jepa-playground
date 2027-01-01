## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `7131919`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 27,700 | 1,360 |
| 16 | 32,000 | 1,380 |
| 256 | 32,200 | 1,370 |

Measure it on your machine:

```bash
jepa-playground bench-env pusht
```
