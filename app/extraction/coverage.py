"""Helpers for summarizing extraction page and region coverage."""

from collections import Counter


def is_region_unresolved(region: dict) -> bool:
    """Return True when a serialized region is blocked, failed, or lacks verified visual outcome."""
    status = region["status"]
    visual_outcome = region.get("visual_outcome")
    if status in {"blocked", "failed"}:
        return True
    if visual_outcome not in {None, "extracted"}:
        return True
    if visual_outcome is None and region.get("planned_tool") == "PaddleOCR-VL" and status != "preserved":
        return True
    return False


def summarize_extraction_coverage(pages: list[dict]) -> dict:
    """Summarize page statuses, visual outcomes, and unresolved regions from serialized pages."""
    page_counts = Counter(page["status"] for page in pages)
    visual_outcomes = Counter()
    unresolved = []

    for page in pages:
        for region in page["regions"]:
            visual_outcome = region.get("visual_outcome")
            if visual_outcome is not None:
                visual_outcomes[visual_outcome] += 1
            if is_region_unresolved(region):
                unresolved.append(
                    {
                        "page": page["page_number"],
                        "region_id": region["region_id"],
                        "bbox": region.get("bbox"),
                        "status": region["status"],
                        "reason": region["reason"],
                        "visual_outcome": visual_outcome,
                    }
                )

    return {
        "pages": dict(page_counts),
        "visual_outcomes": dict(visual_outcomes),
        "unresolved_regions": unresolved,
    }
