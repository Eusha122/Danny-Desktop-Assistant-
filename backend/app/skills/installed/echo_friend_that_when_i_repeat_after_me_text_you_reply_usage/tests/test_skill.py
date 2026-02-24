import unittest
from your_skill_module import run

class TestEchoFriend(unittest.TestCase):
    def test_run(self):
        result = run('echo friend that when i repeat after me text you reply usage', {})
        self.assertTrue(result['matched'])

    def test_unrelated_input(self):
        result = run('Hello, world!', {})
        self.assertFalse(result['matched'])
