"""Exercise shared CLI and web image commands without loading any files."""

import unittest
from unittest.mock import Mock

import main


class ContextCommandTests(unittest.TestCase):
    def test_image_paths(self):
        for argument, expected in (
            (r"C:\Users\me\pic.png", r"C:\Users\me\pic.png"),
            (r"C:\Users\My\ Folder\pic.png", r"C:\Users\My Folder\pic.png"),
            (r'images\my\"pic\".png', 'images\\my"pic".png'),
            (r'"\\server\share\my \"pic\".png"', r'\\server\share\my "pic".png'),
            (r"C:\Users\O\'Neil\pic.png", r"C:\Users\O'Neil\pic.png"),
            (r"\\server\My\ Share\pic.png", r"\\server\My Share\pic.png"),
            (r"'C:\My Files\pic.png'", r"C:\My Files\pic.png"),
            (r"images/pic\(1\).png", "images/pic(1).png"),
            (r"pic\(1\).png", "pic(1).png"),
            (r"\\server\share\pic.png", r"\\server\share\pic.png"),
            (r'"\\server\share\my pic.png"', r"\\server\share\my pic.png"),
            (r"images\pic.png", r"images\pic.png"),
            (r'"C:\My Files\pic.png"', r"C:\My Files\pic.png"),
            ("'images/my  pic.png'", "images/my  pic.png"),
            (r"images/my\ pic.png", "images/my pic.png"),
            (r'images/\"pic\".png', 'images/"pic".png'),
            ("images/my pic.png", "images/my pic.png"),
        ):
            for action in ("add", "remove"):
                with self.subTest(action=action, argument=argument):
                    assistant = Mock(spec=main.CodeAssist)
                    main.handle_context_command(assistant, f"/context image {action} {argument}")
                    getattr(assistant, f"{action}_context_image").assert_called_once_with(expected)

    def test_one_shot_cleanup(self):
        assistant = main.CodeAssist.__new__(main.CodeAssist)
        assistant.context_images = [object()]
        assistant._clear_used_context_images(False)
        self.assertEqual(len(assistant.context_images), 1)
        assistant._clear_used_context_images(True)
        self.assertEqual(assistant.context_images, [])

    def test_non_path_commands(self):
        assistant = Mock(spec=main.CodeAssist)
        main.handle_context_command(assistant, "/context image list")
        assistant.list_context_images.assert_called_once_with()
        for target in ("1", "all"):
            main.handle_context_command(assistant, f"/context image remove {target}")
            assistant.remove_context_image.assert_called_with(target)
        main.handle_context_command(assistant, "/context clear")
        assistant.clear_context.assert_called_once_with()

    def test_unclosed_quote(self):
        for action in ("add", "remove"):
            for argument in ('"pic.png', r'"C:\Users\pic.png', r"'\\server\pic.png"):
                with self.subTest(action=action, argument=argument):
                    assistant = Mock(spec=main.CodeAssist)
                    result = main.handle_context_command(assistant, f"/context image {action} {argument}")
                    self.assertIn("Invalid /context command", result)
                    self.assertEqual(assistant.mock_calls, [])
