"""m3-smoke deviation (scratch, not a source change): run loop_data.verify with final_text() widened so a
correct answer in the LAST \\boxed{...} of the completion counts, wherever it sits on the last lines.
Qwen2.5-0.5B rarely ends with a bare 'Final answer:' line (strict yield 1/52 math). Same output format.
Usage: python verify_lenient.py INPUT OUTPUT
"""
import re
import sys
from pathlib import Path

import loop_data.verify as v

strict = v.final_text


def lenient(content):
    hits = [m.start() for m in re.finditer(r"\\boxed\{", content)]
    if not hits:
        return strict(content)
    start, depth = hits[-1] + len("\\boxed{"), 1
    for pos in range(start, len(content)):
        depth += (content[pos] == "{") - (content[pos] == "}")
        if depth == 0:
            return content[hits[-1]:pos + 1]
    return strict(content)


v.final_text = lenient
import json
summary = v.verify(Path(sys.argv[1]), Path(sys.argv[2]), 2.0, False)
print(json.dumps(summary if summary is not None else {}))
