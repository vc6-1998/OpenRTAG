import re


def collect_undirected_edges(adj):
    rows, cols = adj.nonzero()
    return [(row, col) for row, col in zip(rows, cols) if row < col]


def format_edge_relevance_prompt(template, text_u, text_v):
    return (
        f"{template}"
        f"The title and abstract of the first paper: \n{text_u}\n"
        f"The title and abstract of the second paper: \n{text_v}\n"
    )


def format_binary_edge_prompt(template_l, template_r, text_u, text_v):
    return (
        f"{template_l}"
        f"The title and abstract of the first paper: {text_u}\n"
        f"The title and abstract of the second paper: {text_v}\n"
        f"{template_r}"
    )


def parse_relevance_score(text, default_score=3):
    try:
        match = re.search(r'"Relevance Score":\s*(\d+)', text)
        if match:
            value = int(match.group(1))
            if 1 <= value <= 6:
                return value

        match = re.search(r"\b[1-6]\b", text)
        if match:
            return int(match.group())
    except Exception:
        pass
    return default_score


def parse_binary_connection_decision(text):
    return "true" in text.lower()
