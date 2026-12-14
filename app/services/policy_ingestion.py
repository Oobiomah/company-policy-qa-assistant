"""Load Markdown policy documents while preserving citation source text."""

from dataclasses import dataclass
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_DIRECTORY = PROJECT_ROOT / "data" / "policies"

_TITLE_PATTERN = re.compile(r"^#\s+(.+?)\s*$")
_SECTION_PATTERN = re.compile(r"^##[ \t]+([0-9]+)\.[ \t]+(.+?)[ \t]*$")
_METADATA_PATTERN = re.compile(
    r"^\*\*.+? · Policy (?P<policy_code>[^·]+) · "
    r"Version (?P<version>[^·]+) · Effective (?P<effective_date>[^·]+) · "
    r"Owner: (?P<owner>.+)\*\*$"
)


class PolicyDocumentError(ValueError):
    """Raised when a policy document cannot be parsed without guessing."""


@dataclass(frozen=True, slots=True)
class PolicyMetadata:
    policy_code: str | None = None
    version: str | None = None
    effective_date: str | None = None
    owner: str | None = None


@dataclass(frozen=True, slots=True)
class PolicySection:
    number: str
    heading: str
    source_text: str


@dataclass(frozen=True, slots=True)
class PolicyDocument:
    doc_id: str
    title: str
    metadata: PolicyMetadata
    preamble: str
    sections: tuple[PolicySection, ...]


def load_policy_documents(
    policy_directory: Path | str | None = None,
) -> tuple[PolicyDocument, ...]:
    """Load and parse all Markdown policies from a project-relative directory."""
    directory = _resolve_policy_directory(policy_directory)
    if not directory.exists():
        raise FileNotFoundError(f"Policy directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Policy path is not a directory: {directory}")

    policy_paths = sorted(path for path in directory.glob("*.md") if path.is_file())
    if not policy_paths:
        raise ValueError(f"No Markdown policy documents found in: {directory}")

    return tuple(_parse_policy_document(path) for path in policy_paths)


def _resolve_policy_directory(policy_directory: Path | str | None) -> Path:
    if policy_directory is None:
        return DEFAULT_POLICY_DIRECTORY

    directory = Path(policy_directory).expanduser()
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    return directory.resolve()


def _parse_policy_document(path: Path) -> PolicyDocument:
    try:
        with path.open("r", encoding="utf-8", newline="") as source_file:
            source_text = source_file.read()
    except UnicodeDecodeError as error:
        raise PolicyDocumentError(f"Policy document is not valid UTF-8: {path}") from error

    title_matches: list[tuple[int, str]] = []
    section_matches: list[tuple[int, str, str]] = []
    offset = 0

    for line in source_text.splitlines(keepends=True):
        line_text = line.rstrip("\r\n")
        title_match = _TITLE_PATTERN.fullmatch(line_text)
        if title_match:
            title_matches.append((offset, title_match.group(1)))

        if line_text.startswith("##") and not line_text.startswith("###"):
            section_match = _SECTION_PATTERN.fullmatch(line_text)
            if section_match is None:
                raise PolicyDocumentError(
                    f"Malformed section heading in {path}: {line_text!r}"
                )
            section_matches.append(
                (offset, section_match.group(1), section_match.group(2))
            )
        offset += len(line)

    if len(title_matches) != 1:
        raise PolicyDocumentError(
            f"Expected exactly one level-one document title in {path}; "
            f"found {len(title_matches)}"
        )
    if not section_matches:
        raise PolicyDocumentError(f"No numbered sections found in: {path}")
    if title_matches[0][0] >= section_matches[0][0]:
        raise PolicyDocumentError(f"Document title must precede sections in: {path}")

    expected_number = 1
    for _, number, _ in section_matches:
        if int(number) != expected_number:
            raise PolicyDocumentError(
                f"Non-sequential section numbering in {path}: "
                f"expected {expected_number}, found {number}"
            )
        expected_number += 1

    first_section_offset = section_matches[0][0]
    preamble = source_text[:first_section_offset]
    metadata = _extract_metadata(preamble)
    sections = tuple(
        PolicySection(
            number=number,
            heading=heading,
            source_text=source_text[
                start:(
                    section_matches[index + 1][0]
                    if index + 1 < len(section_matches)
                    else len(source_text)
                )
            ],
        )
        for index, (start, number, heading) in enumerate(section_matches)
    )

    return PolicyDocument(
        doc_id=path.stem,
        title=title_matches[0][1],
        metadata=metadata,
        preamble=preamble,
        sections=sections,
    )


def _extract_metadata(preamble: str) -> PolicyMetadata:
    for line in preamble.splitlines():
        match = _METADATA_PATTERN.fullmatch(line.strip())
        if match:
            return PolicyMetadata(
                policy_code=match.group("policy_code").strip(),
                version=match.group("version").strip(),
                effective_date=match.group("effective_date").strip(),
                owner=match.group("owner").strip(),
            )
    return PolicyMetadata()
