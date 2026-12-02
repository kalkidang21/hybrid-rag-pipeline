"""Step 3: Index-Card Chunker — cuts long documents into small, labeled cards."""

from dataclasses import dataclass
import re
from src.loader import Document, load_documents


@dataclass
class Chunk:
    """One small 'index card' cut out of a document."""
    chunk_id: str
    source: str
    section: str
    text: str


HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.+)$")


def split_by_headings(text: str) -> list[tuple[str, str]]:
    """Split a Markdown document wherever a heading (#, ##, ###) appears."""
    sections = []
    title = "Overview"
    lines = []

    for line in text.splitlines():
        match = HEADING_PATTERN.match(line.strip())
        if match:
            body = "\n".join(lines).strip()
            if body:
                sections.append((title, body))
            title = match.group(2).strip()
            lines = []
        else:
            lines.append(line)

    body = "\n".join(lines).strip()
    if body:
        sections.append((title, body))

    return sections


def split_long_section(text: str, max_chars: int = 750, overlap: int = 120) -> list[str]:
    """If a single section is too long, split it on paragraphs with a small overlap."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces = []
    current = ""

    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + 2 + len(para) <= max_chars:
            current = f"{current}\n\n{para}"
        else:
            pieces.append(current)
            # Repeat the last ~120 chars on the next card so context isn't cut in half
            tail = current[-overlap:].strip()
            current = f"{tail}\n\n{para}" if tail else para

    if current:
        pieces.append(current)

    return pieces


def chunk_documents(documents: list[Document], max_chars: int = 750, overlap: int = 120) -> list[Chunk]:
    """Turn a list of Documents into clean, labeled index cards (Chunks)."""
    cards = []

    for doc in documents:
        sections = split_by_headings(doc.content)
        card_num = 0

        for section_title, section_body in sections:
            for piece in split_long_section(section_body, max_chars=max_chars, overlap=overlap):
                card_num += 1
                cards.append(
                    Chunk(
                        chunk_id=f"{doc.source}#card-{card_num}",
                        source=doc.source,
                        section=section_title,
                        text=f"[{doc.source} | {section_title}]\n{piece}",
                    )
                )

    return cards


if __name__ == "__main__":
    docs = load_documents("docs")
    cards = chunk_documents(docs)
    print(f"Turned {len(docs)} documents into {len(cards)} index cards!\n")
    print("--- Example Card #1 ---")
    print(cards[2].text)
    print("\n--- Example Card #2 ---")
    print(cards[10].text)
