import json
import logging
import math
import os
import random
from collections import deque
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pygame


TILE_SIZE = 40
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
BASE_MAP = (
    "####################",
    "#....#.............#",
    "#....#....~~~......#",
    "#....#....~~~......#",
    "#==================#",
    "#..###.............#",
    "#..#...............#",
    "#..#.....####......#",
    "#........#.........#",
    "#........#....~~~..#",
    "#....###......~~~..#",
    "#..............#...#",
    "#..~~~.........#...#",
    "#..~~~.............#",
    "####################",
)
MAP_FRAME = tuple(
    "#" * len(BASE_MAP[0])
    if row_index in (0, len(BASE_MAP) - 1)
    else f"#{'.' * (len(BASE_MAP[0]) - 2)}#"
    for row_index in range(len(BASE_MAP))
)
MAP_EXAMPLES = (
    BASE_MAP,
    (
        "####################",
        "#.............~~~..#",
        "#..###........~~~..#",
        "#.................##",
        "#......~~~.........#",
        "#......~~~.........#",
        "#..................#",
        "#..####............#",
        "#..................#",
        "#.............###..#",
        "#.............#....#",
        "#.............#....#",
        "#..~~~.............#",
        "#..~~~.............#",
        "####################",
    ),
    (
        "####################",
        "#..~~~.............#",
        "#..~~~..####.......#",
        "#.......#..........#",
        "#.......#..~~~.....#",
        "#.......#..~~~.....#",
        "#..................#",
        "#....###...........#",
        "#..................#",
        "#..........####....#",
        "#..........#.......#",
        "#..~~~.....#.......#",
        "#..~~~.............#",
        "#..................#",
        "####################",
    ),
)
MAP = tuple("".join(tile * 2 for tile in row) for row in BASE_MAP for _ in range(2))
MAP_WIDTH = len(MAP[0])
MAP_HEIGHT = len(MAP)
VIEW_WIDTH = 800
VIEW_HEIGHT = 600
HUD_HEIGHT = 56
HEIGHT = VIEW_HEIGHT + HUD_HEIGHT
FPS = 60
LIGHT_RADIUS = 200
DARKNESS_ALPHA = 255
PLAYER_START = (4, 4)
ENEMY_START = (34, 3)
ENEMY_PROXIMITY = 20
PURSUIT_SECONDS_PER_COIN = 5.0
MAX_ENEMY_SPEED = 3
LOGGER = logging.getLogger(__name__)

MAP_TILES = {
    ".": "open grass, walkable",
    "=": "path, walkable",
    "~": "water, not walkable",
    "#": "trees, not walkable",
}

COLORS = {
    ".": (112, 190, 105),
    "=": (190, 155, 99),
    "~": (55, 153, 205),
    "#": (68, 119, 68),
}

MOVEMENT = {
    pygame.K_UP: (0, -1),
    pygame.K_w: (0, -1),
    pygame.K_DOWN: (0, 1),
    pygame.K_s: (0, 1),
    pygame.K_LEFT: (-1, 0),
    pygame.K_a: (-1, 0),
    pygame.K_RIGHT: (1, 0),
    pygame.K_d: (1, 0),
}


def load_nvidia_api_key():
    api_key = os.environ.get("NVIDIA_API_KEY")
    if api_key:
        return api_key

    env_path = Path(__file__).with_name(".env")
    if not env_path.is_file():
        return None

    for line in env_path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        if not separator:
            continue
        if name.strip().removeprefix("export ").strip() == "NVIDIA_API_KEY":
            return value.strip().strip("\"'")
    return None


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


def generate_base_map():
    api_key = load_nvidia_api_key()
    if not api_key:
        LOGGER.warning("NVIDIA_API_KEY is missing; using the built-in map.")
        return BASE_MAP

    player_start = (PLAYER_START[0] // 2, PLAYER_START[1] // 2)
    enemy_start = (ENEMY_START[0] // 2, ENEMY_START[1] // 2)
    map_examples = "\n\n".join(
        f"Example {index}:\n{json.dumps({'map': example}, indent=2)}"
        for index, example in enumerate(MAP_EXAMPLES, start=1)
    )
    prompt = (
        f"Generate a game map as a JSON object with one key, 'map', whose value is "
        f"an array of {len(BASE_MAP)} strings. Every string must be exactly "
        f"{len(BASE_MAP[0])} characters. Start from this frame and replace the "
        "interior '.' placeholders with map contents, keeping the outer '#' "
        "border unchanged:\n"
        f"{json.dumps({'map': MAP_FRAME}, indent=2)}\n"
        "Tile rules: '.' is open grass and '=' is a path; both are walkable. "
        "'#' is trees and '~' is water; both are non-walkable. Include at least "
        "four interior non-walkable tiles using '#' and/or '~'; the outer "
        "border does not count. "
        "The player's "
        f"starting tile at row {player_start[1]}, column {player_start[0]} and "
        f"the monster's starting tile at row {enemy_start[1]}, column "
        f"{enemy_start[0]} must be walkable ('.' or '='). All walkable tiles "
        "must be connected.\n"
        f"Here are examples of valid maps for format and style:\n{map_examples}\n"
        "Create a new map following these rules. Return only the JSON object."
    )
    for attempt in range(2):
        request_body = json.dumps(
            {
                "model": NVIDIA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1024,
                "reasoning_effort": "none",
                "stream": False,
            }
        ).encode("utf-8")
        request = Request(
            NVIDIA_API_URL,
            data=request_body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
            content = result["choices"][0]["message"]["content"]
            generated_map = parse_map_response(content)
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            LOGGER.warning("Map generation failed (%s); using the built-in map.", error)
            return BASE_MAP
        except (ValueError, KeyError, IndexError, TypeError) as error:
            if attempt == 0:
                LOGGER.warning(
                    "Generated map was invalid (%s); requesting one retry.", error
                )
                prompt += (
                    f"\nThe previous map was rejected: {error} "
                    "Return a corrected map that follows all original rules, "
                    "including at least four interior non-walkable tiles. "
                    f"Verify each row has exactly {len(BASE_MAP[0])} characters."
                )
                continue
            LOGGER.warning("Map generation failed (%s); using the built-in map.", error)
            return BASE_MAP

        LOGGER.info("Generated a map with NVIDIA Nemotron.")
        return generated_map

    return BASE_MAP


def install_map(base_map):
    global MAP, MAP_WIDTH, MAP_HEIGHT
    MAP = tuple("".join(tile * 2 for tile in row) for row in base_map for _ in range(2))
    MAP_WIDTH = len(MAP[0])
    MAP_HEIGHT = len(MAP)


def is_walkable(position):
    x, y = position
    return 0 <= x < MAP_WIDTH and 0 <= y < MAP_HEIGHT and MAP[y][x] not in "#~"


def random_coin_position(player, enemy):
    available_tiles = [
        (x, y)
        for y, row in enumerate(MAP)
        for x, tile in enumerate(row)
        if tile not in "#~" and (x, y) != player and (x, y) != enemy
    ]
    return random.choice(available_tiles)


def tile_distance(first, second):
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def award_coin(score, coins_collected, previous_coin_value, coin_value):
    return (
        score + coin_value,
        coins_collected + 1,
        coin_value,
        previous_coin_value + coin_value,
    )


def enemy_speed_for_score(score):
    return min(1 + score, MAX_ENEMY_SPEED)


def pursuit_duration(coins_collected):
    return PURSUIT_SECONDS_PER_COIN * max(coins_collected, 1)


def camera_position(player):
    camera_x = max(
        0,
        min(
            player[0] * TILE_SIZE + TILE_SIZE // 2 - VIEW_WIDTH // 2,
            MAP_WIDTH * TILE_SIZE - VIEW_WIDTH,
        ),
    )
    camera_y = max(
        0,
        min(
            player[1] * TILE_SIZE + TILE_SIZE // 2 - VIEW_HEIGHT // 2,
            MAP_HEIGHT * TILE_SIZE - VIEW_HEIGHT,
        ),
    )
    return camera_x, camera_y


def is_in_view(position, camera_x, camera_y):
    x = position[0] * TILE_SIZE - camera_x
    y = position[1] * TILE_SIZE - camera_y
    return (
        x + TILE_SIZE > 0 and x < VIEW_WIDTH and y + TILE_SIZE > 0 and y < VIEW_HEIGHT
    )


def random_enemy_position(player, coin):
    available_tiles = [
        (x, y)
        for y, row in enumerate(MAP)
        for x, tile in enumerate(row)
        if tile not in "#~"
        and (x, y) != player
        and (x, y) != coin
        and tile_distance((x, y), player) > ENEMY_PROXIMITY
    ]
    return random.choice(available_tiles)


def handle_pursuit_timeout(enemy, player, coin, coins_collected):
    camera_x, camera_y = camera_position(player)
    if is_in_view(enemy, camera_x, camera_y):
        remaining = pursuit_duration(coins_collected)
        LOGGER.info(
            "Pursuit timer expired while monster is visible; continuing for %.1f seconds.",
            remaining,
        )
        return enemy, remaining, True

    relocated_enemy = random_enemy_position(player, coin)
    LOGGER.info("Pursuit ended; monster relocated to tile %s.", relocated_enemy)
    return relocated_enemy, 0.0, False


def next_step_toward(start, target):
    if start == target:
        return start

    previous = {start: None}
    frontier = deque([start])
    while frontier:
        x, y = frontier.popleft()
        for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if neighbor in previous or not is_walkable(neighbor):
                continue
            previous[neighbor] = (x, y)
            if neighbor == target:
                frontier.clear()
                break
            frontier.append(neighbor)

    if target not in previous:
        return start

    step = target
    while previous[step] != start:
        step = previous[step]
    return step


def draw_map(screen, camera_x, camera_y):
    first_x = camera_x // TILE_SIZE
    first_y = camera_y // TILE_SIZE
    last_x = min(MAP_WIDTH, (camera_x + VIEW_WIDTH) // TILE_SIZE + 1)
    last_y = min(MAP_HEIGHT, (camera_y + VIEW_HEIGHT) // TILE_SIZE + 1)

    for row_index in range(first_y, last_y):
        for column_index in range(first_x, last_x):
            tile = MAP[row_index][column_index]
            x = column_index * TILE_SIZE - camera_x
            y = row_index * TILE_SIZE - camera_y
            pygame.draw.rect(screen, COLORS[tile], (x, y, TILE_SIZE, TILE_SIZE))

            if tile == "~":
                pygame.draw.line(
                    screen, (117, 204, 231), (x + 8, y + 14), (x + 28, y + 14), 2
                )
                pygame.draw.line(
                    screen, (117, 204, 231), (x + 16, y + 28), (x + 34, y + 28), 2
                )
            elif tile == "#":
                pygame.draw.rect(screen, (111, 77, 52), (x + 17, y + 22, 7, 15))
                pygame.draw.circle(screen, (42, 91, 56), (x + 20, y + 18), 14)


def draw_character(screen, position, camera_x, camera_y, color):
    center = (
        position[0] * TILE_SIZE + TILE_SIZE // 2 - camera_x,
        position[1] * TILE_SIZE + TILE_SIZE // 2 - camera_y,
    )
    pygame.draw.circle(screen, color, center, 13)
    pygame.draw.circle(screen, (55, 45, 40), (center[0] - 4, center[1] - 2), 2)
    pygame.draw.circle(screen, (55, 45, 40), (center[0] + 4, center[1] - 2), 2)


def create_light_mask():
    diameter = LIGHT_RADIUS * 2 + 1
    center = LIGHT_RADIUS
    mask = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
    for y in range(diameter):
        distance_y = y - center
        for x in range(diameter):
            distance = math.hypot(x - center, distance_y)
            strength = max(0.0, 1.0 - distance / LIGHT_RADIUS)
            alpha = round(DARKNESS_ALPHA * strength)
            mask.set_at((x, y), (0, 0, 0, alpha))
    return mask


def apply_player_light(screen, darkness, light_mask, player, camera_x, camera_y):
    darkness.fill((0, 0, 0, DARKNESS_ALPHA))
    player_center = (
        player[0] * TILE_SIZE + TILE_SIZE // 2 - camera_x,
        player[1] * TILE_SIZE + TILE_SIZE // 2 - camera_y,
    )
    darkness.blit(
        light_mask,
        light_mask.get_rect(center=player_center),
        special_flags=pygame.BLEND_RGBA_SUB,
    )
    screen.blit(darkness, (0, 0))


def reset_game():
    player = PLAYER_START
    enemy = ENEMY_START
    coin = random_coin_position(player, enemy)
    return player, enemy, coin, 0, 0, 0, 1


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    install_map(generate_base_map())
    pygame.init()
    screen = pygame.display.set_mode((VIEW_WIDTH, HEIGHT))
    pygame.display.set_caption("Vivid Valley")
    darkness = pygame.Surface((VIEW_WIDTH, VIEW_HEIGHT), pygame.SRCALPHA)
    light_mask = create_light_mask()
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 22)
    pygame.key.set_repeat(140, 90)

    player, enemy, coin, score, coins_collected, previous_coin_value, coin_value = (
        reset_game()
    )
    monster_pursuing = False
    pursuit_remaining = 0.0
    enemy_move_timer = 0.0
    running = True
    while running:
        elapsed = clock.tick(FPS) / 1000
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in MOVEMENT:
                    dx, dy = MOVEMENT[event.key]
                    destination = (player[0] + dx, player[1] + dy)
                    if is_walkable(destination):
                        player = destination
                        if player == coin:
                            (
                                score,
                                coins_collected,
                                previous_coin_value,
                                coin_value,
                            ) = award_coin(
                                score,
                                coins_collected,
                                previous_coin_value,
                                coin_value,
                            )
                            coin = random_coin_position(player, enemy)
                            LOGGER.info(
                                "Collected coin worth %d points; score is %d.",
                                previous_coin_value,
                                score,
                            )
                            if monster_pursuing:
                                pursuit_remaining += PURSUIT_SECONDS_PER_COIN
                                LOGGER.info(
                                    "Monster pursuit extended to %.1f seconds.",
                                    pursuit_remaining,
                                )
                        if player == enemy:
                            LOGGER.info("Monster caught the player; restarting game.")
                            (
                                player,
                                enemy,
                                coin,
                                score,
                                coins_collected,
                                previous_coin_value,
                                coin_value,
                            ) = reset_game()
                            monster_pursuing = False
                            pursuit_remaining = 0.0
                            enemy_move_timer = 0.0

        if not monster_pursuing and tile_distance(player, enemy) <= ENEMY_PROXIMITY:
            monster_pursuing = True
            pursuit_remaining = pursuit_duration(coins_collected)
            enemy_move_timer = 0.0
            LOGGER.info(
                "Monster started pursuing for %.1f seconds.",
                pursuit_remaining,
            )

        if monster_pursuing:
            pursuit_remaining -= elapsed
            if pursuit_remaining <= 0:
                enemy, pursuit_remaining, monster_pursuing = handle_pursuit_timeout(
                    enemy,
                    player,
                    coin,
                    coins_collected,
                )
                enemy_move_timer = 0.0
            else:
                enemy_move_timer += elapsed
                enemy_speed = enemy_speed_for_score(score)
                enemy_move_interval = 1.0 / enemy_speed
                while enemy_move_timer >= enemy_move_interval:
                    enemy_move_timer -= enemy_move_interval
                    enemy = next_step_toward(enemy, player)
                    if enemy == player:
                        LOGGER.info("Monster caught the player; restarting game.")
                        (
                            player,
                            enemy,
                            coin,
                            score,
                            coins_collected,
                            previous_coin_value,
                            coin_value,
                        ) = reset_game()
                        monster_pursuing = False
                        pursuit_remaining = 0.0
                        enemy_move_timer = 0.0
                        break

        camera_x, camera_y = camera_position(player)

        draw_map(screen, camera_x, camera_y)

        coin_center = (
            coin[0] * TILE_SIZE + TILE_SIZE // 2 - camera_x,
            coin[1] * TILE_SIZE + TILE_SIZE // 2 - camera_y,
        )
        pygame.draw.circle(screen, (255, 213, 65), coin_center, 10)
        pygame.draw.circle(screen, (255, 239, 145), coin_center, 5)
        draw_character(screen, enemy, camera_x, camera_y, (205, 79, 74))
        draw_character(screen, player, camera_x, camera_y, (248, 205, 132))

        apply_player_light(
            screen,
            darkness,
            light_mask,
            player,
            camera_x,
            camera_y,
        )

        pygame.draw.rect(screen, (35, 44, 49), (0, VIEW_HEIGHT, VIEW_WIDTH, HUD_HEIGHT))
        coin_status = font.render(
            f"Points: {score}   Coins: {coins_collected}   Next coin: {coin_value} points",
            True,
            (239, 242, 226),
        )
        controls = font.render(
            "Move: WASD / arrows   Quit: Esc",
            True,
            (239, 242, 226),
        )
        screen.blit(coin_status, (12, VIEW_HEIGHT + 4))
        screen.blit(controls, (12, VIEW_HEIGHT + 29))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
