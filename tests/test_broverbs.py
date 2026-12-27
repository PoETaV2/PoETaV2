import unittest

from lm_eval.tasks.big_bench.bigbench_tasks import (
    AnalogicalSimilarityTaskGreedy,
    BroverbsHistoryToProverbTaskGreedy,
    BroverbsProverbToHistoryTaskGreedy,
)


class TestBroverbs(unittest.TestCase):
    def test_choice_extraction(self):
        cases = [
            ("B)", "B)"),
            ("b)", "B)"),
            ("  B\n", "B)"),
            ("B\n\nA) is a distractor.", "B)"),
            ("**B)** Texto da alternativa", "B)"),
            ("**B** — justificativa", "B)"),
            ("**Alternativa B.**", "B)"),
            ("Resposta: B", "B)"),
            ("**Resposta correta: B**\n\nA) não se aplica.", "B)"),
            ("A opção **B** é a que melhor corresponde.", "B)"),
            ("A resposta é:\n\n**B) Um provérbio**", "B)"),
            ("<think>A)</think>\nB)", "B)"),
            ("A) ... </think>\nB", "B)"),
            ("A", "A)"),
            ("**Resposta: E**", "E)"),
            ("D) Outra opção.", "D)"),
            ("", ""),
            ("<think>B)", ""),
            ("A história começa aqui. E termina ali.", ""),
            ("Nenhuma das alternativas.", ""),
            ("F)", ""),
            ("AB)", ""),
            ("**B** ou **D**", ""),
            ("A) ou B)", ""),
            ("**B** ou D)", ""),
            ("B) A resposta é C)", ""),
            ("(HTTPS)\n**B) Segunda opção**", "B)"),
        ]
        for cls in (
            BroverbsHistoryToProverbTaskGreedy,
            BroverbsProverbToHistoryTaskGreedy,
        ):
            task = object.__new__(cls)  # Skip dataset download.
            for text, expected in cases:
                with self.subTest(task=cls.__name__, text=text):
                    result = task.process_results({"id": 3, "gold": "B)"}, [text])
                    self.assertEqual(result["debug_info"]["regex_pred"], expected)
                    self.assertEqual(result["debug_info"]["pred"], text.strip())
                    self.assertEqual(result["acc"], int(expected == "B)"))

    def test_other_bigbench_tasks_keep_their_parser(self):
        task = object.__new__(AnalogicalSimilarityTaskGreedy)
        doc = {"id": 7, "gold": "B)"}
        self.assertEqual(task.process_results(doc, ["B"])["acc"], 0)
        self.assertEqual(task.process_results(doc, ["B)"])["acc"], 1)
