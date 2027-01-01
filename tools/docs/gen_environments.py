"""Writes the page of each environment: its handwritten part, then what the environment itself and the code say.

Usage, from the repo root:
    uv run python tools/docs/gen_environments.py
"""

import importlib
import inspect
import json
import pathlib
import statistics
import tomllib
import types
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from jepa_playground import collect, envs, policies
from jepa_playground.policies import expert

TOOLS = pathlib.Path(__file__).resolve().parent
REPO = TOOLS.parent.parent
SOURCE = TOOLS / "fragments" / "environments"
OUT = REPO / "docs" / "environments"
EXTRAS = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["optional-dependencies"]


class Facts(NamedTuple):
    """What the registry does not hold as data: words written here, around numbers read from the environment."""

    action: Callable[[Any], str]  # what an action does
    success: Callable[[Any], str]
    units: str  # of the state column


def _module(env: Any) -> Any:
    return importlib.import_module(type(env).__module__)


def _arm_action(env: Any) -> str:
    x, y, z, turn, _ = env.arm.ACTION_SCALE  # envs/cube.py:51, what an action of 1 asks for
    assert x == y == z
    return (
        f"A move of the gripper from where it is: along x, y and z (1 is {x:g} m), a turn about the vertical "
        f"(1 is {turn:g} radians), and closing (above 0) or opening (below 0)"
    )


def _cube_success(env: Any) -> str:
    distance = _module(env).SUCCESS_DISTANCE  # envs/cube.py:18
    return f"The centre of the cube is within {distance:g} m of its goal"


FACTS = {
    "cube": Facts(
        _arm_action,
        _cube_success,  # envs/cube.py, _at_goal
        "Positions and the closing of the gripper are scaled as in the published episodes. They are not in metres.",
    ),
    "pusht": Facts(
        # envs/pusht.py, step: the target that the controller of the agent steers to for one step
        lambda env: (
            f"The place the agent steers to, relative to where it is. 1 is {_module(env).ACTION_SCALE} pixels of a "
            f"window {_module(env).TABLE} pixels wide"
        ),
        # envs/pusht.py, at_goal
        lambda env: (
            "`agent_x`, `agent_y`, `block_x` and `block_y`, taken as one vector, are less than "
            f"{_module(env).SUCCESS_DISTANCE} pixels of the window from the goal, and `block_angle` is less than "
            f"{np.degrees(_module(env).SUCCESS_ANGLE):g} degrees from it"
        ),
        "Positions are in pixels of the window, not of the image. The angle is in radians.",
    ),
    "reacher": Facts(
        lambda env: "The torque of the shoulder's motor and of the wrist's, as shares of the largest",
        # envs/reacher.py, _at_goal
        lambda env: f"Both joints are within {_module(env).SUCCESS_ANGLE:g} radians of the goal pose",
        "Angles are in radians.",
    ),
    "scene": Facts(
        _arm_action,
        # envs/scene.py, _at_goal
        lambda env: (
            f"{_cube_success(env)}, the drawer and the window are each within the same distance of theirs, and both "
            "locks are as in the goal state"
        ),
        "Positions and the closing of the gripper are scaled as in the published episodes. They are not in metres.",
    ),
    "toy": Facts(
        lambda env: "The move of the disc along x and y, as a share of the image's width",  # envs/toy_world.py:4
        # envs/toy.py, _at_goal
        lambda env: f"The disc is within {_module(env).SUCCESS_RADIUS:g} of the image's width of the goal",
        "Positions are shares of the image's width, from 0 to 1.",
    ),
    "tworoom": Facts(
        lambda env: f"The move of the agent along x and y. 1 is {_module(env).SPEED:g} pixels",
        lambda env: f"The agent is within {_module(env).SUCCESS_DISTANCE:g} pixels of the goal",
        "Positions are in pixels of the image.",
    ),
}


def shape(value: Any) -> str:
    return f"[{', '.join(map(str, value.shape))}]"


def specification(name: str, env: Any) -> str:
    """Returns the table read from a live environment and from one step of a collected episode."""

    entry, facts = envs.find(name), FACTS[name]
    observation, _ = env.reset(seed=0)
    [(episode, _)] = collect.play_episodes(name, policies.make("random", name), [0], max_steps=1)
    columns = {key: value[0] for key, value in episode.items()}

    space = env.action_space
    [low], [high] = np.unique(space.low), np.unique(space.high)
    if isinstance(observation, dict):
        observed = ", ".join(f"`{key}` {shape(value)}" for key, value in observation.items())
    else:
        observed = shape(observation)
    stored_keys = dict.fromkeys((entry.state_column, "proprio"))
    height, width, _ = columns["pixels"].shape
    stored = ", ".join(f"`{key}` {shape(columns[key])}" for key in stored_keys if key in columns)
    goal = "Drawn at each reset"
    if entry.goal_state is not None:
        values = zip(entry.state_names, entry.goal_state, strict=True)
        goal = "The same in every collected episode: " + ", ".join(f"`{key}` {value:.4g}" for key, value in values)

    factors = (f"`{key}`" + " (an angle)" * (key in entry.angles) for key in entry.factors)

    rows = {
        "Action space": f"{shape(space)}, each from {low:g} to {high:g}",
        "Action": facts.action(env),
        "Observation": observed,
        "State in a collected episode": stored,
        "Named factors of variation": ", ".join(factors),
        "Image": f"{width} x {height} pixels, RGB",
        "Goal": goal,
        "Success": facts.success(env),
        "Longest collected episode": f"{entry.max_steps} steps, unless you set `max_steps=`",
    }
    names = ", ".join(f"`{key}`" for key in entry.state_names)
    return "\n\n".join(
        [
            "## Specification",
            "\n".join(
                ["| Property | Value |", "| --- | --- |", *(f"| {key} | {value} |" for key, value in rows.items())]
            ),
            f"The entries of `{entry.state_column}` are, in order, {names}. {facts.units}",
        ]
    )


def install(module: types.ModuleType) -> str:
    """Returns the extras that install the packages the module imports, and Lance for the episodes."""

    packages = {value.__name__.partition(".")[0] for value in vars(module).values() if inspect.ismodule(value)}
    # `envs.make` imports gymnasium for every environment, and `collect` writes with Lance.
    needed = {"data", envs.EXTRAS["gymnasium"], *(envs.EXTRAS[package] for package in packages & envs.EXTRAS.keys())}
    chosen = [extra for extra in EXTRAS if extra in needed]
    assert len(chosen) == len(needed)
    page = ["## Install", f"```bash\npip install 'jepa-playground[{','.join(chosen)}]'\n```"]
    if "mujoco" in needed:
        # pyproject.toml, the comment on override-dependencies
        page.append("Use Python 3.11 or 3.12. dm_control needs labmaze, which has no wheel for Python 3.13.")
    return "\n\n".join(page)


def expert_summary(name: str) -> str:
    """Returns the first sentence of the docstring of the environment's expert."""

    documented = inspect.getdoc(expert.EXPERTS[name])
    if documented is None:  # PushT's expert has a module of its own
        module = importlib.import_module(f"jepa_playground.policies.{name}_expert")
        documented = (module.__doc__ or "").partition(": ")[2]
    sentence = " ".join(documented.split()).partition(". ")[0].rstrip(".")
    return sentence[0].upper() + sentence[1:]


def collecting(name: str) -> str:
    """Returns the command that collects episodes and the policies that can play the environment."""

    acts = {
        "expert": expert_summary(name) if name in expert.EXPERTS else None,
        "random": "Draws each action evenly from the action space",
        "planner": "Plans with a world model trained on this environment. Needs `run=`, its run directory",
    }
    assert acts.keys() == policies.POLICIES.keys()
    works = {policy: text for policy, text in acts.items() if text}
    # an expert episode of toy is shorter than a training window of LeWM.
    first = "random" if name == "toy" else next(iter(works))
    command = f"jepa-playground collect env={name} policy={first} episodes=1000 out=data/{name}.lance"
    page = ["## Collect episodes", f"```bash\n{command}\n```"]
    rows = [f"| `{policy}` | {text} |" for policy, text in works.items()]
    page.append("\n".join(["| Policy | What it does |", "| --- | --- |", *rows]))
    if "expert" not in works:
        page.append("This environment has no `expert`.")
    page.append(
        "`noise=` adds Gaussian noise to the actions of any policy. "
        "For every setting, read [the `collect` command](../reference/commands.md#collect)."
    )
    return "\n\n".join(page)


def speed(name: str) -> str | None:
    """Returns the newest benchmark of the environment, the median of its runs, or None if there is none."""

    runs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for path in sorted((REPO / "benchmarks").rglob("*.json")):
        result = json.loads(path.read_text())
        if result.get("kind") == "bench-env" and result["config"]["env"] == name:
            runs.setdefault((result["meta"]["device_name"], result["meta"]["git_commit"]), []).append(result)
    if not runs:
        print(f"no benchmark of {name} under benchmarks/, leaving out its speed")
        return None
    (machine, commit), newest = max(runs.items(), key=lambda item: max(result["meta"]["time"] for result in item[1]))

    def median(metric: str) -> str:
        value = statistics.median(result["metrics"][metric] for result in newest)
        return f"{float(f'{value:.3g}'):,.0f}"

    rows = [
        f"| {copies} | {median(f'steps_per_second_x{copies}')} | {median(f'render_steps_per_second_x{copies}')} |"
        for copies in newest[0]["data"]["copies"]
    ]
    return "\n\n".join(
        [
            "## Speed",
            f"Environment steps per second, counted over all copies, on one CPU: {machine}. Each number is the median "
            f"of {len(newest)} runs at commit `{commit[:7]}`.",
            "\n".join(["| Copies | Without rendering | With an image of each step |", "| --- | --- | --- |", *rows]),
            f"Measure it on your machine:\n\n```bash\njepa-playground bench-env {name}\n```",
        ]
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, entry in envs.ENVS.items():
        module = importlib.import_module(entry.module)
        env = getattr(module, entry.cls)()
        sections = [
            f"# {entry.cls.removesuffix('Env')}",
            f'<img src="../assets/{name}.gif" width="240">',
            (SOURCE / f"{name}.md").read_text().strip(),
            specification(name, env),
            install(module),
            collecting(name),
            speed(name),
        ]
        (OUT / f"{name}.md").write_text("\n\n".join(filter(None, sections)) + "\n")
        print(f"wrote {OUT / f'{name}.md'}")


if __name__ == "__main__":
    main()
