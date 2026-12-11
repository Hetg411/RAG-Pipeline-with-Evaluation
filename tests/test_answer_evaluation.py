"""Basic tests for answer-evaluation JSON parsing."""

import unittest

from src.evaluation.evaluate_answer import parse_judge_response


class AnswerEvaluationTests(unittest.TestCase):
    def test_valid_judge_json(self) -> None:
        response = (
            '{"correctness": 5, "faithfulness": 4, '
            '"relevance": 5, "feedback": "Clear and supported."}'
        )
        result = parse_judge_response(response)

        self.assertEqual(result["correctness"], 5)
        self.assertEqual(result["faithfulness"], 4)
        self.assertEqual(result["relevance"], 5)
        self.assertEqual(result["feedback"], "Clear and supported.")

    def test_valid_judge_json_in_code_fence(self) -> None:
        response = (
            '```json\n'
            '{"correctness": 3, "faithfulness": 3, '
            '"relevance": 4, "feedback": "Partially supported."}\n'
            '```'
        )
        result = parse_judge_response(response)

        self.assertEqual(result["correctness"], 3)
        self.assertEqual(result["relevance"], 4)

    def test_invalid_score_is_rejected(self) -> None:
        response = (
            '{"correctness": 9, "faithfulness": 4, '
            '"relevance": 5, "feedback": "Invalid score example."}'
        )

        with self.assertRaises(ValueError):
            parse_judge_response(response)


if __name__ == "__main__":
    unittest.main()
