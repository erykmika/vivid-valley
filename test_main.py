import json
import unittest
from unittest.mock import patch

import main


class MapGenerationTests(unittest.TestCase):
    def test_generate_base_map_falls_back_when_api_key_is_missing(self):
        with (
            patch.object(main, "load_nvidia_api_key", return_value=None),
            patch.object(main, "urlopen") as urlopen,
        ):
            generated_map = main.generate_base_map()

        self.assertEqual(generated_map, main.BASE_MAP)
        urlopen.assert_not_called()

    def test_generate_base_map_sends_nvidia_request_and_parses_map(self):
        response_body = json.dumps(
            {"choices": [{"message": {"content": json.dumps({"map": main.BASE_MAP})}}]}
        ).encode("utf-8")

        class FakeResponse:
            def __init__(self, body):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return None

            def read(self):
                return self.body

        with (
            patch.object(main, "load_nvidia_api_key", return_value="test-key"),
            patch.object(
                main, "urlopen", return_value=FakeResponse(response_body)
            ) as urlopen,
        ):
            generated_map = main.generate_base_map()

        request = urlopen.call_args.args[0]
        request_body = json.loads(request.data)
        self.assertEqual(generated_map, main.BASE_MAP)
        self.assertEqual(request_body["model"], main.NVIDIA_MODEL)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertIn(
            json.dumps({"map": main.MAP_FRAME}, indent=2),
            request_body["messages"][0]["content"],
        )
        prompt = request_body["messages"][0]["content"]
        self.assertIn("'.' is open grass and '=' is a path; both are walkable.", prompt)
        self.assertIn("at least four interior non-walkable tiles", prompt)
        for example in main.MAP_EXAMPLES:
            self.assertIn(json.dumps({"map": example}, indent=2), prompt)

    def test_generate_base_map_retries_with_row_length_feedback(self):
        invalid_map = list(main.BASE_MAP)
        invalid_map[4] = invalid_map[4][:-1]
        response_bodies = [
            json.dumps(
                {
                    "choices": [
                        {"message": {"content": json.dumps({"map": invalid_map})}}
                    ]
                }
            ).encode("utf-8"),
            json.dumps(
                {
                    "choices": [
                        {"message": {"content": json.dumps({"map": main.BASE_MAP})}}
                    ]
                }
            ).encode("utf-8"),
        ]

        class FakeResponse:
            def __init__(self, body):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return None

            def read(self):
                return self.body

        with (
            patch.object(main, "load_nvidia_api_key", return_value="test-key"),
            patch.object(
                main,
                "urlopen",
                side_effect=[FakeResponse(body) for body in response_bodies],
            ) as urlopen,
        ):
            generated_map = main.generate_base_map()

        retry_request = urlopen.call_args_list[1].args[0]
        retry_prompt = json.loads(retry_request.data)["messages"][0]["content"]
        self.assertEqual(generated_map, main.BASE_MAP)
        self.assertEqual(urlopen.call_count, 2)
        self.assertIn("row 5: 19 tiles", retry_prompt)

    def test_parse_map_response_accepts_fenced_json(self):
        content = f"```json\n{json.dumps({'map': main.BASE_MAP})}\n```"

        self.assertEqual(main.parse_map_response(content), main.BASE_MAP)

    def test_parse_map_response_rejects_invalid_tile(self):
        invalid_map = list(main.BASE_MAP)
        invalid_map[1] = invalid_map[1].replace(".", "x", 1)

        with self.assertRaisesRegex(ValueError, "outside the allowed set"):
            main.validate_base_map(invalid_map)

    def test_examples_are_valid_and_maps_need_interior_obstacles(self):
        for example in main.MAP_EXAMPLES:
            with self.subTest(example=example):
                self.assertEqual(main.validate_base_map(example), example)

        with self.assertRaisesRegex(ValueError, "interior non-walkable areas"):
            main.validate_base_map(main.MAP_FRAME)

    def test_player_light_reveals_nearby_scene_and_keeps_hud_bright(self):
        screen = main.pygame.Surface((main.VIEW_WIDTH, main.HEIGHT))
        screen.fill((200, 200, 200))
        darkness = main.pygame.Surface(
            (main.VIEW_WIDTH, main.VIEW_HEIGHT), main.pygame.SRCALPHA
        )
        light_mask = main.create_light_mask()

        main.apply_player_light(
            screen,
            darkness,
            light_mask,
            (5, 5),
            0,
            0,
        )

        self.assertGreater(screen.get_at((220, 220)).r, 190)
        self.assertGreater(screen.get_at((320, 220)).r, 50)
        self.assertLess(screen.get_at((320, 220)).r, 150)
        self.assertEqual(screen.get_at((421, 220)).r, 0)
        self.assertEqual(screen.get_at((0, main.VIEW_HEIGHT + 10)).r, 200)


if __name__ == "__main__":
    unittest.main()
