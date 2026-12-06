import logging

from game_controller import GameController
from map_generator import LLMMapGenerator


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    GameController(LLMMapGenerator()).run()


if __name__ == "__main__":
    main()
