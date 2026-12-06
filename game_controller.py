import logging
import math
import random
from collections import deque

import pygame

from game_config import (
    BASE_MAP,
    COLORS,
    DARKNESS_ALPHA,
    ENEMY_PROXIMITY,
    ENEMY_START,
    FPS,
    HEIGHT,
    HUD_HEIGHT,
    LIGHT_RADIUS,
    MAX_ENEMY_SPEED,
    PLAYER_START,
    PURSUIT_SECONDS_PER_COIN,
    TILE_SIZE,
    VIEW_HEIGHT,
    VIEW_WIDTH,
)


LOGGER = logging.getLogger(__name__)
MAP = tuple("".join(tile * 2 for tile in row) for row in BASE_MAP for _ in range(2))
MAP_WIDTH = len(MAP[0])
MAP_HEIGHT = len(MAP)
MINIMAP_TILE_SIZE = 4
MINIMAP_MARGIN = 12
MINIMAP_ALPHA = 128
MINIMAP_BASE = None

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


def install_map(base_map):
    global MAP, MAP_WIDTH, MAP_HEIGHT, MINIMAP_BASE
    MAP = tuple("".join(tile * 2 for tile in row) for row in base_map for _ in range(2))
    MAP_WIDTH = len(MAP[0])
    MAP_HEIGHT = len(MAP)
    MINIMAP_BASE = pygame.Surface(
        (MAP_WIDTH * MINIMAP_TILE_SIZE, MAP_HEIGHT * MINIMAP_TILE_SIZE),
        pygame.SRCALPHA,
    )
    for row_index, row in enumerate(MAP):
        for column_index, tile in enumerate(row):
            pygame.draw.rect(
                MINIMAP_BASE,
                COLORS[tile],
                (
                    column_index * MINIMAP_TILE_SIZE,
                    row_index * MINIMAP_TILE_SIZE,
                    MINIMAP_TILE_SIZE,
                    MINIMAP_TILE_SIZE,
                ),
            )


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


def draw_minimap(screen, player, enemy, coin):
    minimap = MINIMAP_BASE.copy()
    for position, color in (
        (coin, (255, 213, 65)),
        (enemy, (205, 79, 74)),
        (player, (248, 205, 132)),
    ):
        center = (
            position[0] * MINIMAP_TILE_SIZE + MINIMAP_TILE_SIZE // 2,
            position[1] * MINIMAP_TILE_SIZE + MINIMAP_TILE_SIZE // 2,
        )
        pygame.draw.circle(minimap, color, center, MINIMAP_TILE_SIZE // 2)

    pygame.draw.rect(minimap, (255, 255, 255), minimap.get_rect(), 1)
    minimap.set_alpha(MINIMAP_ALPHA)
    screen.blit(
        minimap,
        (
            VIEW_WIDTH - minimap.get_width() - MINIMAP_MARGIN,
            MINIMAP_MARGIN,
        ),
    )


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


class GameController:
    def __init__(self, map_generator):
        self.map_generator = map_generator

    def run(self):
        install_map(self.map_generator.generate())
        pygame.init()
        screen = pygame.display.set_mode((VIEW_WIDTH, HEIGHT))
        pygame.display.set_caption("Vivid Valley")
        darkness = pygame.Surface((VIEW_WIDTH, VIEW_HEIGHT), pygame.SRCALPHA)
        light_mask = create_light_mask()
        clock = pygame.time.Clock()
        font = pygame.font.Font(None, 22)
        pygame.key.set_repeat(140, 90)

        self._reset()
        running = True
        while running:
            elapsed = clock.tick(FPS) / 1000
            running = self._handle_events()
            self._update(elapsed)
            self._draw(screen, darkness, light_mask, font)
            pygame.display.flip()

        pygame.quit()

    def _reset(self):
        (
            self.player,
            self.enemy,
            self.coin,
            self.score,
            self.coins_collected,
            self.previous_coin_value,
            self.coin_value,
        ) = reset_game()
        self.monster_pursuing = False
        self.pursuit_remaining = 0.0
        self.enemy_move_timer = 0.0

    def _handle_events(self):
        running = True
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in MOVEMENT:
                    dx, dy = MOVEMENT[event.key]
                    destination = (self.player[0] + dx, self.player[1] + dy)
                    if is_walkable(destination):
                        self.player = destination
                        if self.player == self.coin:
                            (
                                self.score,
                                self.coins_collected,
                                self.previous_coin_value,
                                self.coin_value,
                            ) = award_coin(
                                self.score,
                                self.coins_collected,
                                self.previous_coin_value,
                                self.coin_value,
                            )
                            self.coin = random_coin_position(self.player, self.enemy)
                            LOGGER.info(
                                "Collected coin worth %d points; score is %d.",
                                self.previous_coin_value,
                                self.score,
                            )
                            if self.monster_pursuing:
                                self.pursuit_remaining += PURSUIT_SECONDS_PER_COIN
                                LOGGER.info(
                                    "Monster pursuit extended to %.1f seconds.",
                                    self.pursuit_remaining,
                                )
                        if self.player == self.enemy:
                            LOGGER.info("Monster caught the player; restarting game.")
                            self._reset()
        return running

    def _update(self, elapsed):
        if not self.monster_pursuing and tile_distance(self.player, self.enemy) <= ENEMY_PROXIMITY:
            self.monster_pursuing = True
            self.pursuit_remaining = pursuit_duration(self.coins_collected)
            self.enemy_move_timer = 0.0
            LOGGER.info(
                "Monster started pursuing for %.1f seconds.",
                self.pursuit_remaining,
            )

        if not self.monster_pursuing:
            return

        self.pursuit_remaining -= elapsed
        if self.pursuit_remaining <= 0:
            self.enemy, self.pursuit_remaining, self.monster_pursuing = (
                handle_pursuit_timeout(
                    self.enemy,
                    self.player,
                    self.coin,
                    self.coins_collected,
                )
            )
            self.enemy_move_timer = 0.0
            return

        self.enemy_move_timer += elapsed
        enemy_move_interval = 1.0 / enemy_speed_for_score(self.score)
        while self.enemy_move_timer >= enemy_move_interval:
            self.enemy_move_timer -= enemy_move_interval
            self.enemy = next_step_toward(self.enemy, self.player)
            if self.enemy == self.player:
                LOGGER.info("Monster caught the player; restarting game.")
                self._reset()
                break

    def _draw(self, screen, darkness, light_mask, font):
        camera_x, camera_y = camera_position(self.player)
        draw_map(screen, camera_x, camera_y)

        coin_center = (
            self.coin[0] * TILE_SIZE + TILE_SIZE // 2 - camera_x,
            self.coin[1] * TILE_SIZE + TILE_SIZE // 2 - camera_y,
        )
        pygame.draw.circle(screen, (255, 213, 65), coin_center, 10)
        pygame.draw.circle(screen, (255, 239, 145), coin_center, 5)
        draw_character(screen, self.enemy, camera_x, camera_y, (205, 79, 74))
        draw_character(screen, self.player, camera_x, camera_y, (248, 205, 132))
        apply_player_light(
            screen,
            darkness,
            light_mask,
            self.player,
            camera_x,
            camera_y,
        )
        draw_minimap(screen, self.player, self.enemy, self.coin)

        pygame.draw.rect(screen, (35, 44, 49), (0, VIEW_HEIGHT, VIEW_WIDTH, HUD_HEIGHT))
        coin_status = font.render(
            f"Points: {self.score}   Coins: {self.coins_collected}   "
            f"Next coin: {self.coin_value} points",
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
