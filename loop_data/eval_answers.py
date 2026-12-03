"""Answer normalization for the fixed evaluation scorers."""
import re

from .pool import normalized
from .verify import math_text, numeric

BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
LABEL = re.compile(r"(?:final\s+)?answer\s*(?::|\bis\b)\s*", re.I)
OPTION = re.compile(r"^(?:\(([A-Z])\)|([A-Z])(?=$|[\s.:)–—-]))", re.I)
SHORT_FRAC = re.compile(r"\\(?:d|t)?frac\s*(\{[+-]?\d+\}|[0-9])\s*(\{[+-]?\d+\}|[0-9])")
UNITS = re.compile(
    r"\s*(?:degrees?|radians?|dollars?|cents?|units?|square units?|cubic units?|"
    r"(?:square |cubic )?(?:inches|feet|yards?|miles?|[ckm]?meters?|centimeters?|kilometers?|"
    r"liters?|grams?|seconds?|minutes?|hours?|days?|cm|mm|km|m|ft|kg|g|s|h)"
    r"(?:\^?[23]|²|³)?)(?:\s+squared|\s+cubed)?$", re.I,
)


def boxed_contents(text):
    for match in BOX.finditer(text):
        start = match.end()
        depth = 1
        for index in range(start, len(text)):
            depth += (text[index] == "{") - (text[index] == "}")
            if depth == 0:
                yield text[start:index]
                break
        else:
            yield ""


def answer_text(content):
    text = content.strip().replace("**", "").replace("__", "")
    labels = list(LABEL.finditer(text))
    if labels:
        text = text[labels[-1].end():].strip()
        return text.splitlines()[0].strip().strip("`").rstrip(".").strip() if text else ""
    lines = [line.strip().strip("`") for line in text.splitlines() if line.strip().strip("`")]
    return lines[-1].rstrip(".").strip() if lines else ""


def number_answer(text):
    value = text.strip().replace("\\$", "").replace("−", "-")
    value = re.sub(r"\\(?:left|right|quad|qquad)\b|\\[,;! ]", "", value)
    value = value.strip().strip("$").strip()
    if value.startswith((r"\(", r"\[")) and value.endswith((r"\)", r"\]")):
        value = value[2:-2].strip()
    boxes = list(boxed_contents(value))
    if boxes:
        if len(boxes) != 1:
            return None
        value = boxes[0].strip()
    value = re.sub(r"^(?:the\s+)?(?:value\s+of\s+)?[a-zA-Z][a-zA-Z0-9_]*\s*=\s*", "", value)
    value = re.sub(r"\s*(?:\^\s*(?:\{\\circ\}|\\circ)|°)$", "", value)
    unit = re.search(r"\s*\\(?:text|mathrm)\{([a-zA-Z][a-zA-Z -]{0,28})\}(?:\^?[23])?$", value)
    if unit and not re.search(r"\b(?:or|and|approximately)\b", unit[1], re.I):
        value = value[:unit.start()]
    else:
        value = re.sub(r"\s*\\(?:text|mathrm)\{([^{}]*)\}$", r" \1", value)
    value = UNITS.sub("", value).strip().strip("$").strip()
    value = SHORT_FRAC.sub(lambda m: f"{m[1].strip('{}')}/{m[2].strip('{}')}", value)
    value = math_text(value)
    if len(value) > 1 and (value[0], value[-1]) in {("(", ")"), ("[", "]")}:
        value = value[1:-1].strip()
    result = numeric(value)
    return (result, value.endswith("%")) if result is not None else None


def option_answer(value):
    match = OPTION.match(value)
    return (match[1] or match[2]).upper() if match else None


def grade_answer(content, check, difficulty, stem=""):
    """Return True/False for parsed answers and None for unsupported formats."""
    value = answer_text(content)
    expected = check["answer"]
    if not value:
        return None
    if check["kind"] == "math":
        actual_number = number_answer(value)
        if actual_number is None and not LABEL.search(content):
            boxes = list(boxed_contents(content))
            if len(boxes) == 1:
                actual_number = number_answer(boxes[0])
        expected_number = number_answer(expected)
        return actual_number == expected_number if actual_number is not None and expected_number is not None else None

    expected = answer_text(expected)
    boxes = list(boxed_contents(value))
    if len(boxes) == 1:
        value = boxes[0]
    if re.fullmatch(r"\([A-Z]\)", expected):
        actual = option_answer(value)
        if actual is not None:
            return actual == expected[1]
        for letter, option in re.findall(r"(?m)^\s*\(([A-Z])\)\s*([^\r\n]+)", stem):
            if normalized(answer_text(option)) == normalized(value):
                return letter == expected[1]
        return None
    if difficulty in {"dyck_languages", "bracket_completion"}:
        actual = re.sub(r"[\s,`]", "", value)
        return actual == re.sub(r"\s", "", expected) if re.fullmatch(r"[\[\](){}<>]+", actual) else None
    if difficulty == "word_sorting":
        actual = re.sub(r"[,;]", " ", value)
        return normalized(actual) == normalized(expected) if re.fullmatch(r"[\w\s'-]+", actual) else None
    if number_answer(expected) is not None:
        actual = number_answer(value)
        return actual == number_answer(expected) if actual is not None else None
    if normalized(expected) in {"yes", "no", "true", "false", "valid", "invalid"}:
        match = re.match(r"^(yes|no|true|false|valid|invalid)\b", value, re.I)
        return normalized(match[1]) == normalized(expected) if match else None
    return normalized(value) == normalized(expected)
