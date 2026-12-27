import unittest
from app.generation.request_checks import audit_locator, statement_locator, explicit_total_columns, verification_tasks


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.task = dict(periods=["2026-27"], source_ids=["mail"],
                         search_terms=["total actual 2026-27", "total estimate 2026-27"])
        self.request = dict(status="applicable", source_id="mail",
                            request="Give total grant and non-grant expenditure: total actual and total estimate for 2026‑27.")
    def columns(self, *requests):
        return explicit_total_columns(self.task, requests, ["grant", "non grant"])

    def test_columns(self):
        self.assertEqual(self.columns(self.request), ["total actual", "total estimate"])

    def test_duplicates(self):
        self.assertFalse(self.columns(self.request, self.request))

    def test_source(self):
        self.assertFalse(self.columns(dict(self.request, source_id="other")))
        self.assertFalse(self.columns(dict(self.request, status="superseded")))

    def test_wrong_period(self):
        self.task["periods"] = ["2027-28"]
        self.assertFalse(self.columns(self.request))

    def test_missing_hint(self):
        self.task["search_terms"].pop()
        self.assertFalse(self.columns(self.request))
        self.task["source_requests"] = [self.request["request"]]
        self.assertEqual(self.columns(self.request), ["total actual", "total estimate"])

    def test_locator(self):
        requirement = "PDF pages with the Statement of Revenue"
        scope = "From the Statement of Revenue, compare sales."
        self.assertTrue(statement_locator(requirement, scope, "Total revenue"))
        self.assertFalse(statement_locator(requirement, scope, "Total tax"))
        self.assertFalse(statement_locator(requirement + " and guidance", scope, "Revenue"))
        self.assertFalse(statement_locator(requirement, "unrelated", "Revenue"))

    def test_audit(self):
        self.assertTrue(audit_locator("Auditor’s report pages in the PDF"))
        self.assertFalse(audit_locator("Auditor’s report pages in the PDF and management response"))

    def test_production_shapes_recover_only_source_bound_periods_and_figure_operation(self):
        recent = "Report Group total operating expenses in 2026–27 and 2025‑26."
        relative = "Compare Group total assets shown in Figure 4 with exact statement amounts for both years. Explain rounding."
        unbound = "Report an unrelated balance in 2030-31."
        def request(quote, source="mail"):
            return {"source_id": source, "status": "applicable", "request": quote}

        def task(quote, source="mail"):
            return {"kind": "retrieve", "objective": "Model paraphrase", "periods": [], "source_ids": [source],
                    "source_requests": [quote], "search_terms": [], "evidence_requirements": []}

        plan = dict(requests=[request(recent), request(relative), request(unbound, "other")],
                    tasks=[task(recent), task(relative), task(unbound)])
        temporal, comparison, untouched = verification_tasks(plan)
        self.assertEqual(temporal["periods"], ["2026–27", "2025‑26"])
        self.assertEqual(comparison["periods"], temporal["periods"])
        self.assertEqual({item["operation"] for item in comparison["required_operations"]}, {"compare", "retrieve"})
        self.assertEqual(untouched, plan["tasks"][2])
        self.assertEqual(plan["tasks"][1]["periods"], [])
        plan["requests"].append(request(unbound))
        self.assertEqual(verification_tasks(plan)[1]["kind"], "retrieve")
