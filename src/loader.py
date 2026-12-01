"""Step 2: Document Loader — reads .md, .txt, and .pdf files from a folder."""

from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader


@dataclass
class Document:
    """A simple box that holds one file's name and its text."""
    source: str
    content: str


def read_pdf(file_path: Path) -> str:
    """Extract text from every page of a PDF file."""
    reader = PdfReader(str(file_path))
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## Page {page_num}\n{text}")
    return "\n\n".join(pages)


def load_documents(docs_folder: str | Path) -> list[Document]:
    """Open the docs/ folder and read every .md, .txt, and .pdf file."""
    folder = Path(docs_folder)
    supported_types = {".md", ".txt", ".pdf"}
    documents = []

    for file_path in sorted(folder.iterdir()):
        # Skip subfolders or unsupported file types (like images)
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in supported_types:
            continue

        # Read the file text depending on its type
        if file_path.suffix.lower() == ".pdf":
            text = read_pdf(file_path)
        else:
            text = file_path.read_text(encoding="utf-8")

        # Only keep files that actually have text inside
        if text.strip():
            documents.append(Document(source=file_path.name, content=text))

    return documents


if __name__ == "__main__":
    docs = load_documents("docs")
    print(f"Loaded {len(docs)} documents:\n")
    for doc in docs:
        print(f"- {doc.source} ({len(doc.content)} characters)")
