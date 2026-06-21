from typing import List, Tuple


RISK_KEYWORDS = {
    "HIGH": [
        "unlimited liability",
        "no limitation of liability",
        "no cap on liability",
        "governing law of",
    ],
    "MEDIUM": [
        "auto-renewal",
        "automatic renewal",
        "termination for convenience",
        "indemnify",
    ],
}

SUGGESTIONS = {
    "HIGH": "Review this clause for risk exposure and consider negotiating a liability cap.",
    "MEDIUM": "Consider adding safeguards or notice periods to reduce risk.",
}


def assess_clause(text: str) -> Tuple[str, List[str], List[str]]:
    lowered = text.lower()
    rationale: List[str] = []
    suggestions: List[str] = []
    risk_level = "LOW"

    # Specific semantic checks instead of naive keywords
    has_payment = any(w in lowered for w in ["payment", "fee", "commission", "pricing"])
    has_payment_details = any(w in lowered for w in ["%", "percent", "escrow", "timing", "closing date", "reimburse"])

    has_indemnity = any(w in lowered for w in ["indemnify", "indemnification", "hold harmless"])

    has_auto_renewal = any(w in lowered for w in ["auto-renewal", "automatic renewal"])
    has_termination_convenience = "termination for convenience" in lowered

    has_unlimited_liability = any(w in lowered for w in ["unlimited liability", "no limitation of liability", "no cap on liability"])
    has_limitation_obligations = any(w in lowered for w in ["not obligated", "no obligation to purchase"])

    # High Risk conditions
    if has_unlimited_liability:
        risk_level = "HIGH"
        rationale.append("Detected potential unlimited liability or missing liability cap.")
        suggestions.append("Review this clause for risk exposure and consider negotiating a liability cap.")
    elif has_indemnity:
        risk_level = "HIGH"
        rationale.append("Indemnification provision detected. This is a critical risk allocation area.")
        suggestions.append("Ensure the scope of indemnification is mutual or reasonably limited.")

    # Medium Risk conditions
    elif has_auto_renewal or has_termination_convenience:
        risk_level = "MEDIUM"
        rationale.append("Found provisions for auto-renewal or termination for convenience.")
        suggestions.append("Consider adding safeguards, clear notice periods, or rights to cure.")
    elif has_limitation_obligations:
        risk_level = "MEDIUM"
        rationale.append("Found limitations of obligations (e.g., party is not obligated to perform).")
        suggestions.append("Check that this limitation of obligation aligns with the expected baseline commitment.")
    elif has_payment and not has_payment_details:
        risk_level = "MEDIUM"
        rationale.append("Payment terms identified, but exact fees, timing, or percentages appear vague or disconnected.")
        suggestions.append("Clarify the exact payment timing, fee percentage, and mechanisms (e.g., escrow).")

    # Low Risk conditions (or specific well-formed conditions)
    elif has_payment and has_payment_details:
        risk_level = "LOW"
        rationale.append("Payment obligations identified. Fee structure, payment timing, or reimbursement mechanisms are defined.")
        suggestions.append("No obvious critical missing payment details detected, but verify the exact figures.")

    if not rationale and risk_level == "LOW":
        rationale.append("No critical risk patterns detected in this clause.")

    return risk_level, rationale, suggestions

