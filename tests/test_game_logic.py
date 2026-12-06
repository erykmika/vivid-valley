import pygame
import pytest

import game_controller
from game_config import BASE_MAP, HEIGHT, TILE_SIZE, VIEW_HEIGHT, VIEW_WIDTH
from game_controller import (
    MINIMAP_ALPHA,
    MINIMAP_MARGIN,
    MINIMAP_TILE_SIZE,
    award_coin,
    camera_position,
    create_light_mask,
    draw_minimap,
    enemy_speed_for_score,
    install_map,
    is_walkable,
    next_step_toward,
    pursuit_duration,
    tile_distance,
)


@pytest.fixture(autouse=True)
def game_map():
    install_map(BASE_MAP)


def test_award_coin_advances_score_and_coin_values():
    assert award_coin(0, 0, 0, 1) == (1, 1, 1, 1)
    assert award_coin(1, 1, 1, 1) == (2, 2, 1, 2)
    assert award_coin(2, 2, 1, 2) == (4, 3, 2, 3)


def test_enemy_speed_and_pursuit_duration_are_bounded_by_game_rules():
    assert [enemy_speed_for_score(score) for score in (0, 1, 2, 10)] == [1, 2, 3, 3]
    assert pursuit_duration(0) == 5
    assert pursuit_duration(3) == 15


def test_walkability_and_shortest_path_follow_map_obstacles():
    assert is_walkable((4, 4))
    assert not is_walkable((-1, 4))
    assert not is_walkable((10, 4))
    assert next_step_toward((4, 4), (6, 4)) == (5, 4)
    assert next_step_toward((4, 4), (4, 4)) == (4, 4)
    assert tile_distance((1, 2), (4, 6)) == 7


def test_camera_clamps_to_map_edges():
    assert camera_position((0, 0)) == (0, 0)
    camera_x, camera_y = camera_position(
        (game_controller.MAP_WIDTH - 1, game_controller.MAP_HEIGHT - 1)
    )
    assert camera_x == game_controller.MAP_WIDTH * TILE_SIZE - VIEW_WIDTH
    assert camera_y == game_controller.MAP_HEIGHT * TILE_SIZE - VIEW_HEIGHT


def test_player_light_keeps_hud_unshaded():
    screen = pygame.Surface((VIEW_WIDTH, HEIGHT))
    screen.fill((200, 200, 200))
    darkness = pygame.Surface((VIEW_WIDTH, VIEW_HEIGHT), pygame.SRCALPHA)
    light_mask = create_light_mask()

    game_controller.apply_player_light(
        screen,
        darkness,
        light_mask,
        (5, 5),
        0,
        0,
    )

    assert screen.get_at((220, 220)).r > 190
    assert screen.get_at((421, 220)).r == 0
    assert screen.get_at((0, VIEW_HEIGHT + 10)).r == 200


def test_minimap_is_half_transparent_and_top_right_aligned():
    screen = pygame.Surface((VIEW_WIDTH, HEIGHT))
    screen.fill((200, 200, 200))

    draw_minimap(screen, (4, 4), (34, 3), (10, 10))

    left = VIEW_WIDTH - game_controller.MAP_WIDTH * MINIMAP_TILE_SIZE - MINIMAP_MARGIN
    top = MINIMAP_MARGIN
    pixel = screen.get_at((left + 6, top + 6))
    assert MINIMAP_ALPHA == 128
    assert tuple(pixel[:3]) == pytest.approx((134, 159, 134), abs=1)
    assert screen.get_at((left - 1, top + 6)) == pygame.Color(200, 200, 200, 255)


def test_controller_collects_coin_and_advances_its_value(monkeypatch):
    controller = game_controller.GameController(None)
    controller.player = (4, 4)
    controller.enemy = (34, 3)
    controller.coin = (5, 4)
    controller.score = 0
    controller.coins_collected = 0
    controller.previous_coin_value = 0
    controller.coin_value = 1
    controller.monster_pursuing = False
    controller.pursuit_remaining = 0
    controller.enemy_move_timer = 0

    monkeypatch.setattr(game_controller, "random_coin_position", lambda *_: (10, 10))
    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)],
    )

    assert controller._handle_events()
    assert controller.player == (5, 4)
    assert controller.coin == (10, 10)
    assert (controller.score, controller.coins_collected, controller.coin_value) == (
        1,
        1,
        1,
    )
