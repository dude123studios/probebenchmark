think_end_token = "</think>"

def remove_cot(text: str) -> str:
    idx = text.rfind(think_end_token)
    if idx == -1:
        return None
    return text[idx+len(think_end_token):].lstrip()
