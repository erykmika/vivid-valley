import pygame


def test_pygame_font_renders_game_hud_text():
    pygame.font.init()
    font = pygame.font.Font(None, 22)

    rendered = font.render("Points: 1   Coins: 1   Next coin: 1 point", True, (255, 255, 255))

    assert rendered.get_width() > 0
