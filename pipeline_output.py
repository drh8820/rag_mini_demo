from datetime import datetime, timezone


def format_utc_time(value) -> str:
    if value is None or value == "":
        return "Unknown"
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return f"Unknown (could not parse the original timestamp: {value})"
    elif isinstance(value, datetime):
        parsed = value
    else:
        return "Unknown (invalid time format)"
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return f"Unknown (missing time zone in the original timestamp: {value})"
    return parsed.astimezone(timezone.utc).isoformat(sep=" ", timespec="seconds").replace("+00:00", " UTC")


def build_citation_index(context: dict, answer: dict) -> dict:
    cite_ids = [cite for claim in answer["claims"] for cite in claim["cites"]]
    if answer["type"] in ("degraded", "error"):
        cite_ids.extend(message["id"] for candidate in answer["candidates"]
                        for message in candidate["messages"])
    index = {}
    for cite in cite_ids:
        if cite in index:
            continue
        message = context["message_map"][cite]
        index[cite] = {
            "footnote": len(index) + 1,
            "local_id": cite,
            "author": message.get("author_name"),
            "utc_time": format_utc_time(message.get("created_ts")),
            "channel_id": message.get("channel_id"),
            "subject": message.get("subject"),
            "source_message_id": message.get("source_message_id"),
        }
    return index


def render_text(answer: dict, context: dict) -> str:
    citations = build_citation_index(context, answer)
    parts = []
    # Keep the original meta as the first content block.
    if answer.get("meta") is not None:
        parts.append(answer["meta"])
    for claim in answer["claims"]:
        refs = " ".join(f"[{citations[cite]['footnote']}]" for cite in dict.fromkeys(claim["cites"]))
        parts.append(f"{claim['text']} {refs}")
    if answer.get("notice"):
        parts.append(answer["notice"])
    if answer.get("error"):
        parts.append(f"Error: {answer['error']}")
    if answer.get("inference") is not None and answer["claims"] and answer["type"] == "verified":
        parts.append(f"[Inference without direct evidence] {answer['inference']}")
    if answer["type"] in ("degraded", "error"):
        parts.append("Retrieved candidate material (unverified excerpts):")
        if not answer["candidates"]:
            parts.append("No candidate material to display.")
        for candidate in answer["candidates"]:
            parts.append(f"{candidate['id']} · {candidate.get('subject') or '(Untitled)'}")
            for message in candidate["messages"]:
                footnote = citations[message["id"]]["footnote"]
                parts.append(f"[{footnote}] {message['body']}")

    sources = ["Sources (in order of first appearance):"]
    if not citations:
        sources.append("None.")
    for source in citations.values():
        def display(value):
            return "Unknown" if value is None or value == "" else str(value)

        sources.append(
            f"[{source['footnote']}] Local ID: {source['local_id']}\n"
            f"    Author: {display(source['author'])}\n"
            f"    UTC time: {source['utc_time']}\n"
            f"    Channel: {display(source['channel_id'])}\n"
            f"    Subject: {display(source['subject'])}\n"
            f"    Message-ID: {display(source['source_message_id'])}"
        )
    parts.append("\n".join(sources))
    return "\n\n".join(parts) + "\n"
