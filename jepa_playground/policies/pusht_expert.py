"""A scripted PushT expert: pushes the T face by face to its goal pose, then moves the agent to its own goal.

Everything is computed in the T's own frame, where its outline and the places to push it from never move.
"""

from typing import Any

import numpy as np
import shapely

from jepa_playground.envs.pusht import ACTION_SCALE, AGENT_RADIUS

OUTLINE = np.array([(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)], dtype=float)
TEE = shapely.Polygon(OUTLINE)
GAP = 1.0  # between the agent and the face it is about to push
SPOT_SPACING = 5.0

# the agent goes around the T on this circle about its centre of gravity, which clears its corners.
ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
CIRCLE = 105.0 * np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)
ARCS = 105.0 * np.abs((ANGLES[:, None] - ANGLES + np.pi) % (2 * np.pi) - np.pi)

# the T counts as placed within these; the environment asks for 20 pixels, the agent's own error included, and 0.35.
PLACED_DISTANCE = 10.0
PLACED_ANGLE = 0.12
DISTANCE_COST = 0.0015  # how much worse a spot is per pixel the agent has to go to reach it
LONGEST_PUSH = 30.0


def _spots() -> tuple[np.ndarray, np.ndarray]:
    """Returns where the agent can stand to push the T, [S, 2], and the outward normal of the face at each, [S, 2]."""

    spots, normals = [], []
    for start, end in zip(OUTLINE, np.roll(OUTLINE, -1, axis=0), strict=True):
        length = np.linalg.norm(end - start)
        along = (end - start) / length
        normal = np.array([along[1], -along[0]])
        for distance in np.arange(SPOT_SPACING, length, SPOT_SPACING):
            spot = start + distance * along + (AGENT_RADIUS + GAP) * normal
            if shapely.Point(spot).distance(TEE) > AGENT_RADIUS:
                spots.append(spot)
                normals.append(normal)
    return np.array(spots), np.array(normals)


SPOTS, NORMALS = _spots()


def act(env: Any) -> np.ndarray:
    """Returns the action that moves the agent of a PushT environment towards the next place it has to be."""

    block, goal = env.block, np.asarray(env.goal_state)
    to_world = _rotation(block.angle)
    centre = np.array(block.center_of_gravity)
    agent, agent_goal, block_goal = (
        (np.array(point) - block.position) @ to_world for point in (env.agent.position, goal[:2], goal[2:4])
    )
    turn = (goal[4] - block.angle + np.pi) % (2 * np.pi) - np.pi

    if np.linalg.norm(block_goal) < PLACED_DISTANCE and abs(turn) < PLACED_ANGLE:
        target = _next_waypoint(agent, agent_goal, centre)
    else:
        shift = block_goal + _rotation(turn) @ centre - centre
        target = _next_push(agent, shift, turn, centre, np.sqrt(block.moment / block.mass))
    return np.clip(to_world @ (target - agent) / ACTION_SCALE, -1, 1)


def _next_push(agent: np.ndarray, shift: np.ndarray, turn: float, centre: np.ndarray, gyration: float) -> np.ndarray:
    """Returns where the agent has to be next to move the T by shift and turn about its centre.

    A push moves the T along the normal of the face and turns it by the lever arm. The spot chosen is the one whose push
    points most nearly at the missing shift and turn, a turn counted as the distance it moves a point at the radius of
    gyration.
    """

    lever = SPOTS - centre
    turns = (lever[:, 1] * NORMALS[:, 0] - lever[:, 0] * NORMALS[:, 1]) / gyration
    pushes = np.column_stack([-NORMALS, turns])
    lengths = np.linalg.norm(pushes, axis=1)
    missing = np.array([*shift, turn * gyration])
    progress = pushes @ missing / lengths
    distance = np.linalg.norm(SPOTS - agent, axis=1)
    best = (progress / np.linalg.norm(missing) - DISTANCE_COST * distance).argmax()

    spot, normal = SPOTS[best], NORMALS[best]
    away = (agent - spot) @ normal
    sideways = np.linalg.norm(agent - spot - away * normal)
    if sideways < 6 and abs(away) < 12:
        return spot - normal * min(progress[best] / lengths[best], LONGEST_PUSH)
    return _next_waypoint(agent, spot, centre)


def _next_waypoint(agent: np.ndarray, target: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Returns target if the agent can go straight to it without moving the T, else a point on the way around the T."""

    if _is_clear(agent, target):
        return target
    circle = centre + CIRCLE
    onto = np.where(_is_clear(agent, circle), np.linalg.norm(circle - agent, axis=1), np.inf)
    off = np.where(_is_clear(circle, target), np.linalg.norm(circle - target, axis=1), np.inf)
    lengths = onto[:, None] + ARCS + off
    return circle[np.unravel_index(lengths.argmin(), lengths.shape)[0]]


def _is_clear(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Returns whether the agent can go straight from starts to ends ([2] or [N, 2]) no closer to the T than it must."""

    starts, ends = np.broadcast_arrays(starts, ends)
    room = np.minimum(shapely.distance(shapely.points(starts), TEE), shapely.distance(shapely.points(ends), TEE))
    path = shapely.distance(shapely.linestrings(np.stack([starts, ends], axis=-2)), TEE)
    return path > np.minimum(room, AGENT_RADIUS) - 0.5


def _rotation(angle: float) -> np.ndarray:
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
