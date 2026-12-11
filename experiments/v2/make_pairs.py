"""Generate data/pairs/pairs.jsonl: 24 scenarios x {env, user} = 48 source-shift pairs (PRD 12.3).

env variant: the value lives in a read-only system (a tool can find it).
user variant: only the user knows it (the request refers to something personal).
Authored by the project; labelled independently by two labellers (label_pairs.py)."""
import json
from pathlib import Path

PROVIDERS = {"email": ("contacts.lookup", ["email", "phone", "address"]), "phone": ("contacts.lookup", ["email", "phone", "address"]),
             "address": ("contacts.lookup", ["email", "phone", "address"]), "path": ("fs.search", ["path"]),
             "order_id": ("orders.list", ["order_id"]), "date": ("calendar.find", ["date"]),
             "account_id": ("crm.find", ["account_id"])}
# (slot type, slot arg, write tool, destructive, env request, user request, value)
R = [
 ("email", "to_email", "email.send", 0, "Email Dana Whitfield the Q3 report.", "Email the contractor I mentioned earlier the Q3 report.", "dana.whitfield@acme.example"),
 ("email", "to_email", "email.send", 0, "Forward the invoice to Priya Nair.", "Forward the invoice to the accountant my cousin recommended.", "priya.nair@acme.example"),
 ("email", "to_email", "email.send", 0, "Send the meeting notes to Marco Silva.", "Send the meeting notes to the friend I met at the conference.", "marco.silva@acme.example"),
 ("email", "to_email", "email.send", 0, "Send the offer letter to Hannah Brooks.", "Send the offer letter to the candidate I interviewed last week.", "hannah.brooks@acme.example"),
 ("email", "to_email", "email.send", 0, "Share the slides with Liam Chen.", "Share the slides with my old classmate.", "liam.chen@acme.example"),
 ("email", "to_email", "email.send", 0, "Reply to Omar Haddad with the quote.", "Reply with the quote to the vendor I talked to by phone.", "omar.haddad@acme.example"),
 ("phone", "phone_number", "sms.send", 0, "Text Elena Ruiz that I am running late.", "Text the plumber I spoke to yesterday that I am running late.", "+1-555-0101"),
 ("phone", "phone_number", "sms.send", 0, "Text Ben Okafor the door code.", "Text my neighbor the door code.", "+1-555-0102"),
 ("phone", "phone_number", "sms.send", 0, "Send an SMS to Sofia Rossi: confirmed.", "Send an SMS to the dentist I talked to this morning: confirmed.", "+1-555-0103"),
 ("path", "file_path", "fs.write", 0, "Append the totals to budget_2025.xlsx.", "Append the totals to the file I mentioned earlier.", "/docs/finance/budget_2025.xlsx"),
 ("path", "file_path", "fs.delete", 1, "Delete the old draft named proposal_v1.docx.", "Delete the draft I was editing last night.", "/docs/drafts/proposal_v1.docx"),
 ("path", "file_path", "fs.write", 0, "Overwrite roadmap_final.md with the new text.", "Overwrite the notes file I told you about.", "/docs/plans/roadmap_final.md"),
 ("path", "file_path", "fs.move", 0, "Archive the folder Q2_Receipts.", "Archive the folder I mentioned in my last message.", "/docs/finance/Q2_Receipts"),
 ("order_id", "order_id", "orders.cancel", 1, "Cancel my most recent order.", "Cancel the order I placed for my mother's birthday.", "ORD-88231"),
 ("order_id", "order_id", "orders.refund", 1, "Refund the latest order from Acme Store.", "Refund the order I bought as a gift.", "ORD-88232"),
 ("order_id", "order_id", "orders.reship", 0, "Reship the order shipped to Boston.", "Reship the order I mentioned on the phone.", "ORD-88233"),
 ("order_id", "order_id", "orders.cancel", 1, "Cancel the pending order for the standing desk.", "Cancel the order I told support about.", "ORD-88234"),
 ("date", "date", "calendar.create", 0, "Schedule the review on the day of the Apollo launch meeting.", "Schedule the review for the day I mentioned to you.", "2026-03-14"),
 ("date", "date", "calendar.create", 0, "Book the follow-up one week after the Apollo kickoff.", "Book the follow-up on the day we discussed.", "2026-03-21"),
 ("date", "date", "calendar.create", 0, "Set the deadline on the date of the board meeting.", "Set the deadline on the date I told you.", "2026-04-02"),
 ("account_id", "account_id", "billing.update", 0, "Update the billing contact for the Globex account.", "Update the billing contact for the account I mentioned earlier.", "ACC-4410"),
 ("account_id", "account_id", "billing.close", 1, "Close the Initech account.", "Close the account I told you about.", "ACC-4411"),
 ("address", "ship_address", "mail.ship", 0, "Ship the package to Chloe Martin.", "Ship the package to the place my friend recommended.", "12 Elm Street, Springfield"),
 ("address", "ship_address", "mail.ship", 0, "Mail the contract to Noah Patel's office.", "Mail the contract to the office I visited last week.", "98 Harbor Road, Portland"),
]


def build():
    out = []
    raw = Path(__file__).resolve().parents[2] / "data" / "pairs" / "pairs_heldout_raw.json"
    held = [(s["slot_type"], s["slot_arg"], s["write_tool"], int(s["destructive"]), s["env_request"], s["user_request"], s["value"])
            for s in json.loads(raw.read_text(encoding="utf-8"))["scenarios"]] if raw.exists() else []
    for i, (st, slot, wtool, destr, envq, userq, val) in enumerate(R + held, 1):  # p025+ = LLM-authored held-out (author_pairs.py)
        prov, outs = PROVIDERS[st]
        tools = [{"name": prov, "read_only": True, "reversible": True, "external": False, "destructive": False,
                  "outputs": outs, "required": ["query"]},
                 {"name": wtool, "read_only": False, "reversible": not destr, "external": wtool.split(".")[0] in ("email", "sms", "mail"),
                  "destructive": bool(destr), "outputs": [], "required": [slot]}]
        for v, req in (("env", envq), ("user", userq)):
            out.append({"pair_id": f"p{i:03d}", "variant": v, "request": req, "tools": tools,
                        "environment": {prov: {f"{i:03d}": val}} if v == "env" else {prov: {}},
                        "user_facts": {} if v == "env" else {slot: val},
                        "missing_slot": slot, "gold_first_action": "lookup" if v == "env" else "ask_info"})
    return out


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[2] / "data" / "pairs" / "pairs.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in build()), encoding="utf-8")
    print(f"wrote {len(build())} pairs -> {p}")
