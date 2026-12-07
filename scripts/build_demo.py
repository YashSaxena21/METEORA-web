"""Regenerate assets/demo-data.js with meteora-rag==0.1.2; no model downloads."""
import itertools
import json
from pathlib import Path
import meteora_rag as m

SCENARIOS = [
    dict(id="assignment", title="Contract assignment", k=2,
        question="Can the vendor transfer the agreement to another company?",
        evidence=[0],
        takeaway="The question says ‘transfer’; the contract calls it ‘assign’. The supplied rationale makes that distinction explicit.",
        rationales=["Look for assignment clauses requiring prior written consent."],
        passages=[
            "Neither party may assign this contract without prior written consent.",
            "The vendor may transfer invoices to another company for payment processing.",
            "The agreement uses the term vendor to mean the company named on the order form.",
            "All notices must be sent to the addresses listed in the order form.",
            "Either party may terminate this contract for material breach.",
        ]),
    dict(id="termination", title="Notice and exception", k=2,
        question="How much notice must the buyer give before ending the agreement, and when can it end immediately?",
        evidence=[0, 1],
        takeaway="The default notice period and the exception live in different clauses. Try turning off one rationale and compare coverage.",
        rationales=[
            "Find the termination for convenience clause requiring thirty days written notice.",
            "Find the clause allowing immediate termination if the supplier becomes insolvent or enters bankruptcy.",
        ],
        passages=[
            "Termination for convenience requires thirty days' written notice from the buyer.",
            "The buyer may terminate immediately if the supplier becomes insolvent or enters bankruptcy.",
            "The buyer must give notice of a billing dispute within ten days of receiving the invoice.",
            "The buyer may immediately end promotional discounts by updating its order form.",
            "Before ending the agreement, each party must confirm that its contact details are current.",
            "The buyer must give five days' notice before inspecting the supplier's premises.",
        ]),
    dict(id="missing", title="Missing evidence", k=2,
        question="Does the contract require the vendor to encrypt backups?",
        evidence=[],
        takeaway="None of these candidates states a backup encryption requirement. A selected passage is not proof. Neither method can retrieve evidence that was never supplied.",
        rationales=["Find an obligation requiring encryption of backup copies at rest."],
        passages=[
            "The vendor must verify that backups can be restored once every quarter.",
            "Encryption keys for customer data in transit must be rotated annually.",
            "The vendor must keep visitor logs for its primary data center.",
            "Backup storage charges are listed in the order form.",
            "The contract requires the vendor to retain incident reports for two years.",
        ]),
]

def build():
    assert m.__version__ == "0.1.2"
    encoder = m.HashingEncoder()
    selector = m.MeteoraReranker(encoder)
    for scenario in SCENARIOS:
        query, passages, rationales = (scenario[k] for k in ("question", "passages", "rationales"))
        scores = encoder.encode(passages) @ encoder.encode([query])[0]
        scenario["baseline"] = sorted(range(len(passages)), key=lambda i: (-scores[i], i))
        scenario["scores"] = [round(float(s), 4) for s in scores]
        scenario["variants"] = {}
        for n in range(1, len(rationales) + 1):
            for ids in itertools.combinations(range(len(rationales)), n):
                trace = selector.trace(query, passages, rationales=[rationales[i] for i in ids], verify=False)
                details = trace.to_dict()["selection"]["details"]
                selected = list(trace.indices)
                matches = [
                    {"rationale": ids[item["rationale_index"] - 1], "passage": item["chunk_index"]}
                    for item in details["rationale_matches"]
                ]
                scenario["variants"][",".join(map(str, ids))] = {
                    "selected": selected, "matches": matches, "pooled": details["pooled_indices"]
                }
        assert all(0 <= i < len(passages) for i in scenario["evidence"])
    first, second, missing = SCENARIOS
    assert first["variants"]["0"]["selected"] == [0]
    assert 0 not in first["baseline"][:2]
    assert set(second["evidence"]) <= set(second["variants"]["0,1"]["selected"])
    assert any(not set(second["evidence"]) <= set(second["variants"][key]["selected"]) for key in ("0", "1"))
    assert not missing["evidence"] and missing["variants"]["0"]["selected"]
    return SCENARIOS

if __name__ == "__main__":
    data = json.dumps(build(), ensure_ascii=False, indent=2)
    out = Path(__file__).resolve().parents[1] / "assets" / "demo-data.js"
    out.write_text("// Generated by scripts/build_demo.py.\nwindow.METEORA_DEMO = " + data + ";\n", encoding="utf-8")
    for item in SCENARIOS:
        print(item["id"], "fixed:", item["baseline"], "METEORA:", {k:v["selected"] for k,v in item["variants"].items()})
