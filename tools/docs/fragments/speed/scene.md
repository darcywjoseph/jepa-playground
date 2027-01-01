## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `970e3f6`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 2,900 | 205 |
| 16 | 2,640 | 207 |
| 256 | 2,880 | 209 |

Measure it on your machine:

```bash
jepa-playground bench-env scene
```
