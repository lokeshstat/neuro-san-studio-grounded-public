# Copyright © 2025-2026 Cognizant Technology Solutions Corp, www.cognizant.com.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# END COPYRIGHT

import json
import logging
import os
import re
from collections import Counter
from typing import Any
from typing import Dict
from typing import List
from typing import Union

from neuro_san.interfaces.coded_tool import CodedTool

DATASET_PATH = "coded_tools/generated/ure_gap_analysis_system/final_master_data.json"
ID_FIELD = "enq_id"
APPROVE_RE = re.compile(r"\bapprov", re.IGNORECASE)
DECLINE_RE = re.compile(r"\bdeclin", re.IGNORECASE)


class UREDataTool(CodedTool):
    """
    Grounded data + analytics access for the URE Gap Analysis System.

    Loads coded_tools/generated/final_master_data.json (1624 real cases) and
    answers factual + aggregate queries so agents never fabricate numbers.

    Record fields: enq_id, tag_id, decision_modified_date, questions (list),
    decisions (list), uw_notes (list of {entry_idx, entry_text}), rules (list).

    Operations (args["operation"]):
      count            -> total record count
      first | sample   -> first n records (args["n"])
      fields           -> field names
      get              -> record where enq_id == args["enq_id"]
      filter           -> records where args["field"] == args["value"] (max n)
      rule_frequency   -> top n rules by case count + approval rate per rule
      rule_cooccur     -> cases triggering BOTH args["rule_a"] and args["rule_b"]
      decision_codes   -> top n decision codes
      search           -> cases whose uw_notes/questions contain args["keyword"]
      approval_stats   -> dataset-wide approve/decline note signals
      overview         -> totals, distinct rules, approval signal summary
    """

    _cache: List[Dict[str, Any]] = None

    def _load(self) -> List[Dict[str, Any]]:
        if UREDataTool._cache is None:
            path = DATASET_PATH if os.path.exists(DATASET_PATH) else "coded_tools/final_master_data.json"
            with open(path, "r", encoding="utf-8") as handle:
                UREDataTool._cache = json.load(handle)
        return UREDataTool._cache

    @staticmethod
    def _notes_text(rec: Dict[str, Any]) -> str:
        return " ".join((nt.get("entry_text") or "") for nt in (rec.get("uw_notes") or []))

    @staticmethod
    def _approved(rec: Dict[str, Any]) -> bool:
        return bool(APPROVE_RE.search(UREDataTool._notes_text(rec)))

    async def async_invoke(self, args: Dict[str, Any], sly_data: Dict[str, Any]) -> Union[Dict[str, Any], str]:
        logger = logging.getLogger(self.__class__.__name__)
        data = self._load()
        op = str(args.get("operation", "count")).lower()
        n = int(args.get("n", 10) or 10)
        logger.info("UREDataTool op=%s n=%d total=%d", op, n, len(data))

        if op == "count":
            return {"record_count": len(data), "dataset_path": DATASET_PATH, "id_field": ID_FIELD}

        if op == "fields":
            return {"fields": list(data[0].keys()) if data else []}

        if op in ("first", "sample"):
            return {"record_count": len(data), "records": data[:n]}

        if op == "get":
            enq_id = args.get("enq_id")
            for rec in data:
                if rec.get(ID_FIELD) == enq_id:
                    return {"record": rec}
            return {"error": f"No record with {ID_FIELD}={enq_id}", "record_count": len(data)}

        if op == "filter":
            field, value = args.get("field"), args.get("value")
            matches = [r for r in data if str(r.get(field)) == str(value)]
            return {"match_count": len(matches), "records": matches[:n]}

        if op == "rule_frequency":
            total, approved = Counter(), Counter()
            for r in data:
                appr = self._approved(r)
                for rule in r.get("rules") or []:
                    total[rule] += 1
                    if appr:
                        approved[rule] += 1
            rows = [
                {"rule": rule, "cases": cnt, "approved_cases": approved[rule],
                 "approval_rate_pct": round(100.0 * approved[rule] / cnt, 1) if cnt else 0.0}
                for rule, cnt in total.most_common(n)
            ]
            return {"record_count": len(data), "rules": rows}

        if op == "rule_cooccur":
            ra, rb = args.get("rule_a"), args.get("rule_b")
            both = [r for r in data if ra in (r.get("rules") or []) and rb in (r.get("rules") or [])]
            appr = sum(1 for r in both if self._approved(r))
            return {"rule_a": ra, "rule_b": rb, "cases_with_both": len(both),
                    "approved_cases": appr, "examples": [r[ID_FIELD] for r in both[:n]]}

        if op == "decision_codes":
            c = Counter()
            for r in data:
                for x in r.get("decisions") or []:
                    c[x.get("decision")] += 1
            return {"top_decision_codes": [{"code": k, "count": v} for k, v in c.most_common(n)]}

        if op == "search":
            kw = str(args.get("keyword", "")).lower()
            hits = [r for r in data if kw and kw in (self._notes_text(r) + " " + json.dumps(r.get("questions") or [])).lower()]
            return {"match_count": len(hits), "approved_in_matches": sum(1 for r in hits if self._approved(r)),
                    "records": [{"enq_id": r[ID_FIELD], "rules": r.get("rules")} for r in hits[:n]]}

        if op == "approval_stats":
            appr = sum(1 for r in data if self._approved(r))
            decl = sum(1 for r in data if DECLINE_RE.search(self._notes_text(r)))
            return {"record_count": len(data), "approved_signal": appr, "declined_signal": decl,
                    "approval_rate_pct": round(100.0 * appr / len(data), 1) if data else 0.0}

        if op == "overview":
            rules = Counter()
            for r in data:
                for rule in r.get("rules") or []:
                    rules[rule] += 1
            appr = sum(1 for r in data if self._approved(r))
            return {"record_count": len(data), "distinct_rules": len(rules),
                    "top_rules": rules.most_common(5), "approved_signal": appr}

        return {"error": f"Unknown operation '{op}'", "record_count": len(data)}
