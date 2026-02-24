# Test 1
import unittest
from your_skill import run

class TestRunFunction(unittest.TestCase):
    def test_run_function(self):
        result = run('repeat after me <text>', {})
        self.assertEqual(result['matched'], False)

# Test 2
import unittest
from your_skill import run

class TestRunFunction(unittest.TestCase):
    def test_run_function(self):
        result = run('repeat after me <text> <more_text>', {})
        self.assertEqual(result['matched'], True)
