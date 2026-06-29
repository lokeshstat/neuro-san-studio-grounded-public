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
from typing import Any
from typing import Dict
from typing import List
from typing import Union

from neuro_san.interfaces.coded_tool import CodedTool

HERE = os.path.dirname(__file__)
DATASET_PATH = os.path.join(HERE, "UW_EXP_2.json")
ID_FIELD = "enq_id"


class UWContextTool(CodedTool):
    """
    Grounded access to UW_EXP_2.json (623 real underwriting case experiences) so
    the DecisionAgent can cite precedent cases instead of fabricating them.

    Args:
      operation (str): count | get | search | sample
      enq_id (str):    case id for "get"
      keyword (str):   text matched against questions + uw_notes for "search"
      n (str/int):     max records to return (default 5)
    """

    _cache: List[Dict[str, Any]] = None

    def _load(self) -> List[Dict[str, Any]]:
        if UWContextTool._cache is None:
            with open(DATASET_PATH, "r", encoding="utf-8") as handle:
                UWContextTool._cache = json.load(handle)
        return UWContextTool._cache

    @staticmethod
    def _text(rec: Dict[str, Any]) -> str:
        notes = " ".join((nt.get("entry_text") or "") for nt in (rec.get("uw_notes") or []))
        ques = " ".join((q.get("answer") or "") + " " + (q.get("definition") or "") for q in (rec.get("questions") or []))
        return f"{notes} {ques}"

    async def async_invoke(self, args: Dict[str, Any], sly_data: Dict[str, Any]) -> Union[Dict[str, Any], str]:
        logger = logging.getLogger(self.__class__.__name__)
        data = self._load()
        op = str(args.get("operation", "count")).lower()
        try:
            n = max(1, int(args.get("n", 5) or 5))
        except (TypeError, ValueError):
            n = 5
        logger.info("UWContextTool op=%s total=%d", op, len(data))

        if op == "count":
            return {"record_count": len(data), "dataset": "UW_EXP_2.json", "id_field": ID_FIELD}

        if op == "sample":
            return {"record_count": len(data), "records": data[:n]}

        if op == "get":
            eid = str(args.get("enq_id", ""))
            for rec in data:
                if str(rec.get(ID_FIELD)) == eid:
                    return rec
            return f"No case with {ID_FIELD}={eid}."

        if op == "search":
            kw = str(args.get("keyword", "")).strip().lower()
            if not kw:
                return "Missing required input: 'keyword'."
            pat = re.compile(re.escape(kw), re.IGNORECASE)
            hits = [r for r in data if pat.search(self._text(r))]
            return {"keyword": kw, "match_count": len(hits), "cases": hits[:n]}

        return f"Unknown operation '{op}'. Use count|get|search|sample."
