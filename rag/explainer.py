"""
Step 4: The RAG explainer - turns the model's numbers into a plain-English explanation.

How it works, in order:
  1. TAKE    the model's result: decision, risk score and top SHAP factors
  2. SEARCH  the filing cabinet (vector database) for notes about those factors   <- Retrieval
  3. ADD     those notes to the instructions for the AI                              <- Augmented
  4. WRITE   the AI writes the explanation, using only those notes                   <- Generation

Test it on its own:
    python rag/explainer.py
"""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = PROJECT_ROOT / "vectordb"

# Open the filing cabinet we built in Step 3 (same meaning finder as before)
_db = Chroma(
    persist_directory=str(VECTOR_DB_DIR),
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
    collection_name="fraud_knowledge",
)

# The writer AI. temperature=0 means "be factual and consistent, not creative".
_llm = ChatOllama(model="llama3.2:3b", temperature=0)

# The instructions we give the writer. The rule "use ONLY the notes" stops it making things up.
PROMPT = """You are an assistant that explains fraud detection decisions to bank fraud analysts.

The fraud model made this decision:
- Decision: {decision}
- Risk score: {risk_score:.2f} (0 = safe, 1 = very risky)
- Main factors (SHAP values; positive = pushed risk UP, negative = pushed risk DOWN),
  with this transaction's ACTUAL value for each factor:
{factors}

Notes you may use:
{notes}

Rules:
- Use ONLY the information in the notes above. If the notes do not explain something, say so.
- Write 3 to 5 short sentences in plain English that a non-technical person can understand.
- Explain ONLY the main factors listed above. Do not mention any other features.
- For each factor, say whether it raised or lowered the risk, using its definition from the notes.
- End with one sentence on what the analyst should do, based on the decision.
- Write in normal sentences, not bullet points.
- Do not use feature names like amount_zscore_24h in the explanation; describe what they mean instead.
- Do not make assumptions about the customer as a person.
- When you mention a factor, you may use its actual value (for example "a payment of 950").
  Never invent numbers that are not given above.

Explanation:"""


def _clean_name(feature):
    """The model adds prefixes like 'num__' or 'cat__'. Remove them: 'num__hour' -> 'hour'."""
    return feature.split("__", 1)[-1]


def _is_anonymous(feature):
    """V1 ... V28 are anonymised features nobody can explain in plain English, so we skip them."""
    name = _clean_name(feature)
    return name.startswith("V") and name[1:].isdigit()


def _format_value(value):
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _format_factors(top_factors, feature_values):
    """Readable lines, e.g. '  - amount: raised the risk (+0.158); actual value = 950.00'."""
    lines = []
    for f in top_factors:
        name = _clean_name(f["feature"])
        direction = "raised the risk" if f["shap_value"] > 0 else "lowered the risk"
        line = f"  - {name}: {direction} ({f['shap_value']:+.3f})"
        if name in feature_values:
            line += f"; actual value = {_format_value(feature_values[name])}"
        lines.append(line)
    return "\n".join(lines)


def explain_decision(decision, risk_score, top_factors, feature_values=None):
    """
    decision     : "Accept", "Monitor" or "Alert"
    risk_score   : number between 0 and 1
    top_factors  : list like [{"feature": "amount_zscore_24h", "shap_value": 0.42}, ...]
    feature_values : optional dict of this transaction's real values, e.g. {"amount": 950.0, "hour": 3}
    """
    feature_values = feature_values or {}

    # 1. TAKE the 3 strongest factors (biggest effect, up or down), skipping anonymised V1-V28
    readable = [f for f in top_factors if not _is_anonymous(f["feature"])]
    top = sorted(readable, key=lambda f: abs(f["shap_value"]), reverse=True)[:3]

    # 2. SEARCH the filing cabinet in two ways:
    #    a) for EACH factor, find its own definition in features.md (so the AI explains the right feature)
    notes = []
    for f in top:
        name = _clean_name(f["feature"])
        notes += _db.similarity_search(
            f"{name}: what it means and why it matters for fraud",
            k=1,
            filter={"source": "features.md"},
        )
    #    b) find guidance on what this decision means and what to do (guidelines and paper)
    notes += _db.similarity_search(f"What does a {decision} decision mean and what should the analyst do?", k=2)

    # remove duplicates (the same chunk can be found twice)
    unique = {}
    for n in notes:
        unique.setdefault(n.page_content, n)
    notes = list(unique.values())

    # 3. ADD the notes to the instructions
    notes_text = "\n\n".join(f"[Source: {n.metadata.get('source', 'unknown')}]\n{n.page_content}" for n in notes)
    prompt = PROMPT.format(
        decision=decision,
        risk_score=risk_score,
        factors=_format_factors(top, feature_values),
        notes=notes_text,
    )

    # 4. WRITE the explanation
    answer = _llm.invoke(prompt).content.strip()

    return {
        "decision": decision,
        "risk_score": risk_score,
        "top_factors": top,
        "explanation": answer,
        "sources": sorted({n.metadata.get("source", "unknown") for n in notes}),
    }


if __name__ == "__main__":
    # A made-up example, shaped exactly like your API's SHAP output
    example_factors = [
        {"feature": "num__amount_zscore_24h", "shap_value": 0.42},
        {"feature": "num__rolling_tx_count_1h", "shap_value": 0.31},
        {"feature": "num__hour", "shap_value": 0.08},
        {"feature": "num__amount", "shap_value": -0.05},
    ]
    example_values = {"amount_zscore_24h": 4.1, "rolling_tx_count_1h": 6, "hour": 3, "amount": 950.0}
    result = explain_decision("Alert", 0.94, example_factors, example_values)

    print("\nDECISION:", result["decision"], f"(risk {result['risk_score']})")
    print("\nTOP FACTORS:")
    for f in result["top_factors"]:
        print(f"  {f['feature']}: {f['shap_value']:+.3f}")
    print("\nEXPLANATION:\n" + result["explanation"])
    print("\nSOURCES:", ", ".join(result["sources"]))
