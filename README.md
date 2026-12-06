# Vivid Valley

A top-down Pygame game with a scrolling 40×30 tile map.

Run it with:

```sh
uv run main.py
```

At startup, the game asks NVIDIA Nemotron to generate a 20×15 base map. Set
`NVIDIA_API_KEY` in a local `.env` file or in the process environment. The
generated map is checked for its dimensions, allowed tiles, borders, starting
positions, and connected walkable areas. If the API key is missing, the request
fails, or the map is invalid, the game logs a warning and uses the built-in map.
Keep `.env` private; it is excluded from Git.

Move with **WASD** or the **arrow keys**. Trees and water block movement.
Collect coins while avoiding the monster. Coin values follow the Fibonacci
sequence (1, 1, 2, 3, 5, ...). Each point increases the monster's chase speed
by one tile per second, up to three tiles per second. It starts chasing when
within 20 tiles and pursues for five seconds per collected coin (five seconds
minimum). Collecting a coin during a chase adds five seconds. When the timer
expires while it is visible, it keeps pursuing; when off-screen, it relocates.
Game events, including coin pickups and pursuit changes, are logged to the
console. Being caught restarts the game. Close the window or press **Esc** to
quit.

Run the test suite with:

```sh
uv run --group dev pytest
```


## TODO

1. A menu with options (play, scoreboard, exit)