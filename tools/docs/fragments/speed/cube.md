## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `970e3f6`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 3,940 | 223 |
| 16 | 3,900 | 226 |
| 256 | 4,020 | 226 |

Measure it on your machine:

```bash
jepa-playground bench-env cube
```
