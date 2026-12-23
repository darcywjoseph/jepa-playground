"""Makes an environment GIF for the README from its expert's episodes, or from a run's last planning evaluation.

Usage: uv run python docs/make_gifs.py tworoom
       uv run python docs/make_gifs.py reacher runs/lewm_reacher
"""

import json
import pathlib
import sys

import numpy as np
from PIL import Image

from jepa_playground import envs, policies
from jepa_playground.data.collect import play_episodes
from jepa_playground.eval.world import SHEET_COLUMNS

OUT = pathlib.Path(__file__).parent / "assets"
TILE = 112  # pixels per episode; a GIF is 2 x 2 of them
GAP = 4  # white pixels between episodes
EPISODES = 4
HOLD = 8  # repeats of the last frame
FRAME_MS = 100
MAX_FRAMES = 40  # of the longest episode
SEEDS = range(16)  # the expert plays these and the first EPISODES it wins are kept


def expert(name: str) -> list[list[np.ndarray]]:
    """Returns the frames of the first episodes the environment's expert wins."""

    played = play_episodes(name, policies.make("expert", name), list(SEEDS), envs.find(name).max_steps)
    won = [list(episode["pixels"].numpy()) for episode, success in played if success]
    if len(won) < EPISODES:
        raise SystemExit(f"the {name} expert won {len(won)} of {len(SEEDS)} episodes; a GIF needs {EPISODES}.")
    return won[:EPISODES]


def planned(run_dir: pathlib.Path) -> list[list[np.ndarray]]:
    """Returns the frames of the first episodes that reached their goal, each cut at the step it got there."""

    records = [json.loads(line) for line in (run_dir / "media.jsonl").read_text().splitlines()]
    records = [record for record in records if record["kind"] == "plan"]
    # keep the last evaluation only.
    records = records[max(index for index, record in enumerate(records) if record["step"] == 0) :]
    chosen = [index for index, reached in enumerate(records[-1]["meta"]["success"]) if reached][:EPISODES]
    if len(chosen) < EPISODES:
        raise SystemExit(f"{run_dir} has {len(chosen)} episodes that reached their goal; a GIF needs {EPISODES}.")
    episodes: list[list[np.ndarray]] = [[] for _ in chosen]
    done = [False] * len(chosen)
    for record in records:
        sheet = np.asarray(Image.open(run_dir / record["path"]).convert("RGB"))
        size = sheet.shape[1] // SHEET_COLUMNS
        for slot, index in enumerate(chosen):
            if done[slot]:
                continue
            row, column = divmod(index, SHEET_COLUMNS)
            episodes[slot].append(sheet[row * size : (row + 1) * size, column * size : (column + 1) * size])
            done[slot] = record["meta"]["success"][index]
    return episodes


def save(name: str, episodes: list[list[np.ndarray]]) -> None:
    """Writes episodes, each a list of [H, W, 3] frames, as one 2 x 2 GIF."""

    # a long episode keeps every few frames and its last, so the file stays small.
    stride = -(-max(len(frames) for frames in episodes) // MAX_FRAMES)
    episodes = [[*frames[:-1:stride], frames[-1]] for frames in episodes]
    length = max(len(frames) for frames in episodes)
    sheets = []
    for step in range(length + HOLD):
        sheet = Image.new("RGB", (2 * TILE + GAP, 2 * TILE + GAP), "white")
        for index, frames in enumerate(episodes):
            frame = Image.fromarray(frames[min(step, len(frames) - 1)]).resize((TILE, TILE), Image.Resampling.LANCZOS)
            sheet.paste(frame, (index % 2 * (TILE + GAP), index // 2 * (TILE + GAP)))
        sheets.append(sheet.quantize(64, method=Image.Quantize.FASTOCTREE))  # keeps the colour of small things
    sheets[0].save(OUT / f"{name}.gif", save_all=True, append_images=sheets[1:], duration=FRAME_MS, loop=0)
    print(f"wrote {OUT / name}.gif, {length} frames")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    save(sys.argv[1], planned(pathlib.Path(sys.argv[2])) if len(sys.argv) == 3 else expert(sys.argv[1]))
