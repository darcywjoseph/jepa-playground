## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `970e3f6`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 87,100 | 1,850 |
| 16 | 119,000 | 1,880 |
| 256 | 122,000 | 1,880 |

Measure it on your machine:

```bash
jepa-playground bench-env reacher
```
