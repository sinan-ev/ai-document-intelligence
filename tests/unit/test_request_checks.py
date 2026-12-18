import unittest
from app.generation.request_checks import audit_locator, statement_locator, explicit_total_columns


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
