import json
import logging
from abc import ABC, abstractmethod
from collections import deque

import requests

from game_config import (
    BASE_MAP,
    ENEMY_START,
    MAP_EXAMPLES,
    MAP_FRAME,
    MAP_TILES,
    PLAYER_START,
)
from nvidia_api import NvidiaAPIConnector


LOGGER = logging.getLogger(__name__)


class BaseMapGenerator(ABC):
    @abstractmethod
    def generate(self):
        raise NotImplementedError


class HardcodedMapGenerator(BaseMapGenerator):
    def generate(self):
        return BASE_MAP


def validate_base_map(candidate):
    if not isinstance(candidate, (list, tuple)) or len(candidate) != len(BASE_MAP):
        raise ValueError(f"Map must contain exactly {len(BASE_MAP)} rows.")

    width = len(BASE_MAP[0])
    invalid_rows = [
        f"row {index}: {len(row)} tiles"
        if isinstance(row, str)
        else f"row {index}: not a string"
        for index, row in enumerate(candidate, start=1)
        if not isinstance(row, str) or len(row) != width
    ]
    if invalid_rows:
        raise ValueError(
            f"Each map row must contain exactly {width} tiles ({', '.join(invalid_rows)})."
        )
    if any(tile not in MAP_TILES for row in candidate for tile in row):
        raise ValueError("Map contains a tile outside the allowed set.")
    if candidate[0] != "#" * width or candidate[-1] != "#" * width:
        raise ValueError("Map must have a wall border.")
    if any(row[0] != "#" or row[-1] != "#" for row in candidate):
        raise ValueError("Map must have a wall border.")
    interior_obstacles = sum(
        tile in "#~" for row in candidate[1:-1] for tile in row[1:-1]
    )
    if interior_obstacles < 4:
        raise ValueError("Map must include interior non-walkable areas.")

    player_start = (PLAYER_START[0] // 2, PLAYER_START[1] // 2)
    enemy_start = (ENEMY_START[0] // 2, ENEMY_START[1] // 2)
    for x, y in (player_start, enemy_start):
        if candidate[y][x] in "#~":
            raise ValueError("Map must leave both starting positions walkable.")

    walkable_tiles = {
        (x, y)
        for y, row in enumerate(candidate)
        for x, tile in enumerate(row)
        if tile not in "#~"
    }
    if not walkable_tiles:
        raise ValueError("Map must contain walkable tiles.")

    reachable = {player_start}
    frontier = deque([player_start])
    while frontier:
        x, y = frontier.popleft()
        for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if neighbor in walkable_tiles and neighbor not in reachable:
                reachable.add(neighbor)
                frontier.append(neighbor)
    if reachable != walkable_tiles:
        raise ValueError("All walkable tiles must be connected.")

    return tuple(candidate)


def parse_map_response(content):
    if not isinstance(content, str):
        raise ValueError("Model response content must be a string.")
    content = content.strip()
    if content.startswith("```"):
        content = content.removeprefix("```json").removeprefix("```").strip()
        if content.endswith("```"):
            content = content[:-3].strip()

    try:
        response = json.loads(content)
        candidate = response["map"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            "Model response must be a JSON object with a 'map' array."
        ) from error
    return validate_base_map(candidate)


class LLMMapGenerator(BaseMapGenerator):
    def __init__(self, connector=None, fallback=None):
        self.connector = connector if connector is not None else NvidiaAPIConnector()
        self.fallback = fallback if fallback is not None else HardcodedMapGenerator()

    def generate(self):
        if not self.connector.is_configured:
            LOGGER.warning("NVIDIA_API_KEY is missing; using the built-in map.")
            return self.fallback.generate()

        player_start = (PLAYER_START[0] // 2, PLAYER_START[1] // 2)
        enemy_start = (ENEMY_START[0] // 2, ENEMY_START[1] // 2)
        map_examples = "\n\n".join(
            f"Example {index}:\n{json.dumps({'map': example}, indent=2)}"
            for index, example in enumerate(MAP_EXAMPLES, start=1)
        )
        interior_row_example = f"#{'.' * (len(BASE_MAP[0]) - 2)}#"
        prompt = (
            f"Generate a game map as a JSON object with one key, 'map', whose value is "
            f"an array of exactly {len(BASE_MAP)} strings. This is a fixed grid with "
            f"exactly {len(BASE_MAP[0])} columns per row. Start from this frame and "
            "replace each interior '.' with exactly one tile character. Never insert "
            "or delete characters, add spaces inside a row, or change the row count. "
            f"Each interior row must have the form '#<{len(BASE_MAP[0]) - 2} tile "
            f"characters>#' and be exactly {len(BASE_MAP[0])} characters long. "
            f"For example, '{interior_row_example}' has exactly "
            f"{len(BASE_MAP[0])} characters. "
            f"Keep the top and bottom rows as {len(BASE_MAP[0])} '#' characters, "
            "and keep the first and last character of every other row as '#'.\n"
            f"{json.dumps({'map': MAP_FRAME}, indent=2)}\n"
            "Tile rules: use only these four characters: '.' (walkable grass), "
            "'=' (walkable path), '#' (non-walkable trees), and '~' (non-walkable "
            "water). Every character inside every row must be one of these; no "
            "spaces or other symbols are allowed. Include at least four interior "
            "non-walkable tiles using '#' and/or '~'; the outer border does not count. "
            "The player's "
            f"starting tile at row {player_start[1]}, column {player_start[0]} and "
            f"the monster's starting tile at row {enemy_start[1]}, column "
            f"{enemy_start[0]} must be walkable ('.' or '='). All walkable tiles "
            "must be connected by up/down/left/right moves; diagonal contact does "
            "not connect tiles. Before responding, check that there are exactly "
            f"{len(BASE_MAP)} rows, each row has exactly {len(BASE_MAP[0])} characters, "
            "and every character is in the allowed set.\n"
            f"Here are examples of valid maps for format and style:\n{map_examples}\n"
            "Create a new map following these rules. Return only the JSON object."
        )

        for attempt in range(2):
            try:
                generated_map = parse_map_response(self.connector.complete(prompt))
            except (requests.exceptions.RequestException, TimeoutError, OSError) as error:
                LOGGER.warning("Map generation failed (%s); using the built-in map.", error)
                return self.fallback.generate()
            except (ValueError, KeyError, IndexError, TypeError) as error:
                if attempt == 0:
                    LOGGER.warning(
                        "Generated map was invalid (%s); requesting one retry.", error
                    )
                    prompt += (
                        f"\nValidation failed: {error}\nRepair the map to fix every "
                        "reported issue. Recheck the fixed row and column counts, "
                        "allowed tile characters, border, starting tiles, minimum "
                        "interior obstacles, and four-direction connectivity before "
                        "returning the corrected JSON object."
                    )
                    continue
                LOGGER.warning("Map generation failed (%s); using the built-in map.", error)
                return self.fallback.generate()

            LOGGER.info("Generated a map with NVIDIA Nemotron.")
            return generated_map

        return self.fallback.generate()
