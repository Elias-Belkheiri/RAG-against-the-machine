"""Code and documentation chunking strategies for Python and Markdown."""

import ast
import logging
import re
from typing import List, Optional, Tuple

from src.models import Chunk
from src.utils import read_file_safe, walk_corpus

logger = logging.getLogger(__name__)


def build_line_offsets(source: str) -> List[int]:
    """Build a lookup table where index i gives the start char offset of line i+1.

    Args:
        source: The full source string.

    Returns:
        List of character start offsets for each 0-indexed line.
    """
    offsets = [0]
    for i, ch in enumerate(source):
        if ch == "\n":
            offsets.append(i + 1)
    return offsets


def split_oversized(
    start_char: int,
    end_char: int,
    max_chunk_size: int,
    overlap: int = 200,
) -> List[Tuple[int, int]]:
    """Split character range [start_char, end_char] into slices <= max_chunk_size.

    Args:
        start_char: Start character index in source.
        end_char: End character index in source.
        max_chunk_size: Maximum allowed chunk size.
        overlap: Character overlap between consecutive sub-chunks.

    Returns:
        List of (start, end) tuples, each with length <= max_chunk_size.
    """
    total_len = end_char - start_char
    if total_len <= max_chunk_size:
        return [(start_char, end_char)]

    effective_overlap = min(overlap, max_chunk_size // 4)
    step = max_chunk_size - effective_overlap
    if step <= 0:
        step = max_chunk_size

    sub_ranges = []
    curr = start_char
    while curr < end_char:
        chunk_end = min(curr + max_chunk_size, end_char)
        sub_ranges.append((curr, chunk_end))
        if chunk_end >= end_char:
            break
        curr = chunk_end - effective_overlap
        if curr <= sub_ranges[-1][0]:
            curr = sub_ranges[-1][0] + step

    return sub_ranges


class BaseChunker:
    """Base class for file chunkers."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize base chunker.

        Args:
            max_chunk_size: Maximum allowed character length for any chunk.

        Raises:
            ValueError: If max_chunk_size is not strictly positive.
        """
        if max_chunk_size <= 0:
            raise ValueError(f"max_chunk_size must be positive, got {max_chunk_size}")
        self.max_chunk_size = max_chunk_size

    def chunk_file(
        self,
        file_path: str,
        source: str,
        start_chunk_id: int = 0,
    ) -> List[Chunk]:
        """Chunk file content into a list of Chunk objects.

        Args:
            file_path: Relative path for grader.
            source: Source code/text content.
            start_chunk_id: Starting integer ID for chunks.

        Returns:
            List of Chunk objects.
        """
        raise NotImplementedError


class PythonChunker(BaseChunker):
    """AST-based chunker for Python files with syntax fallback."""

    def _get_node_span(
        self,
        node: ast.AST,
        line_offsets: List[int],
        source_len: int,
    ) -> Tuple[int, int]:
        """Compute start and end character offsets for an AST node.

        Includes decorators if the node is a FunctionDef or ClassDef.

        Args:
            node: AST node.
            line_offsets: Line start character offsets.
            source_len: Length of source text.

        Returns:
            Tuple of (start_char, end_char).
        """
        start_line = getattr(node, "lineno", 1)
        decorator_list = getattr(node, "decorator_list", None)
        if decorator_list:
            dec_lines = [getattr(d, "lineno", start_line) for d in decorator_list]
            start_line = min(start_line, min(dec_lines))

        end_line = getattr(node, "end_lineno", start_line)
        if start_line - 1 < len(line_offsets):
            start_char = line_offsets[start_line - 1]
        else:
            start_char = source_len

        if end_line < len(line_offsets):
            end_char = line_offsets[end_line]
        else:
            end_char = source_len

        return (start_char, end_char)

    def _fallback_chunking(
        self,
        file_path: str,
        source: str,
        start_chunk_id: int,
    ) -> List[Chunk]:
        """Fallback character/line chunking when AST parsing fails.

        Args:
            file_path: Relative path for grader.
            source: Full text.
            start_chunk_id: Start ID.

        Returns:
            List of Chunk objects.
        """
        chunks: List[Chunk] = []
        slices = split_oversized(0, len(source), self.max_chunk_size, overlap=200)
        curr_id = start_chunk_id
        for s_start, s_end in slices:
            content = source[s_start:s_end]
            if not content.strip():
                continue
            chunks.append(
                Chunk(
                    chunk_id=curr_id,
                    file_path=file_path,
                    first_character_index=s_start,
                    last_character_index=s_end,
                    content=content,
                    chunk_type="python",
                )
            )
            curr_id += 1
        return chunks

    def chunk_file(
        self,
        file_path: str,
        source: str,
        start_chunk_id: int = 0,
    ) -> List[Chunk]:
        """Chunk a Python source string into AST-guided chunks.

        Args:
            file_path: Relative path for grader.
            source: Python source code.
            start_chunk_id: Starting ID for chunks.

        Returns:
            List of validated Chunk objects.
        """
        if not source.strip():
            return []

        try:
            tree = ast.parse(source)
        except Exception as e:
            logger.warning(
                "SyntaxError in %s: %s. Using fallback chunking.", file_path, e
            )

            return self._fallback_chunking(file_path, source, start_chunk_id)

        line_offsets = build_line_offsets(source)
        source_len = len(source)
        chunks: List[Chunk] = []
        curr_id = start_chunk_id
        current_pos = 0
        pending_start: Optional[int] = None
        pending_end: int = 0

        def _flush_pending() -> None:
            """Flush coalesced pending buffer into chunks."""
            nonlocal pending_start, pending_end, curr_id, current_pos
            if pending_start is None:
                return
            pending_len = pending_end - pending_start
            if pending_len <= 0:
                pending_start = None
                pending_end = 0
                return
            pending_text = source[pending_start:pending_end]
            if not pending_text.strip():
                current_pos = max(current_pos, pending_end)
                pending_start = None
                pending_end = 0
                return
            if pending_len <= self.max_chunk_size:
                chunks.append(
                    Chunk(
                        chunk_id=curr_id,
                        file_path=file_path,
                        first_character_index=pending_start,
                        last_character_index=pending_end,
                        content=pending_text,
                        chunk_type="python",
                    )
                )
                curr_id += 1
            else:
                for s_start, s_end in split_oversized(
                    pending_start, pending_end, self.max_chunk_size, overlap=100
                ):
                    c_text = source[s_start:s_end]
                    if c_text.strip():
                        chunks.append(
                            Chunk(
                                chunk_id=curr_id,
                                file_path=file_path,
                                first_character_index=s_start,
                                last_character_index=s_end,
                                content=c_text,
                                chunk_type="python",
                            )
                        )
                        curr_id += 1
            current_pos = max(current_pos, pending_end)
            pending_start = None
            pending_end = 0

        for node in tree.body:
            node_start, node_end = self._get_node_span(node, line_offsets, source_len)
            is_tiny = isinstance(
                node,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.Assign,
                    ast.AnnAssign,
                    ast.AugAssign,
                    ast.Expr,
                ),
            ) and (node_end - node_start < 500)

            if is_tiny:
                candidate_start = (
                    pending_start if pending_start is not None else current_pos
                )
                candidate_len = node_end - candidate_start
                if pending_start is not None and candidate_len > self.max_chunk_size:
                    _flush_pending()
                    candidate_start = current_pos
                    candidate_len = node_end - candidate_start
                if pending_start is None:
                    pending_start = candidate_start
                pending_end = node_end
                continue

            # Non-coalescible: flush any pending before handling node
            _flush_pending()

            # Interstitial code between definitions (imports, globals)
            if node_start > current_pos:
                interstitial = source[current_pos:node_start]
                if interstitial.strip():
                    for s_start, s_end in split_oversized(
                        current_pos, node_start, self.max_chunk_size, overlap=100
                    ):
                        c_text = source[s_start:s_end]
                        if c_text.strip():
                            chunks.append(
                                Chunk(
                                    chunk_id=curr_id,
                                    file_path=file_path,
                                    first_character_index=s_start,
                                    last_character_index=s_end,
                                    content=c_text,
                                    chunk_type="python",
                                )
                            )
                            curr_id += 1

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node_end - node_start <= self.max_chunk_size:
                    c_text = source[node_start:node_end]
                    if c_text.strip():
                        chunks.append(
                            Chunk(
                                chunk_id=curr_id,
                                file_path=file_path,
                                first_character_index=node_start,
                                last_character_index=node_end,
                                content=c_text,
                                chunk_type="python",
                                function_name=node.name,
                            )
                        )
                        curr_id += 1
                else:
                    for s_start, s_end in split_oversized(
                        node_start, node_end, self.max_chunk_size, overlap=200
                    ):
                        c_text = source[s_start:s_end]
                        if c_text.strip():
                            chunks.append(
                                Chunk(
                                    chunk_id=curr_id,
                                    file_path=file_path,
                                    first_character_index=s_start,
                                    last_character_index=s_end,
                                    content=c_text,
                                    chunk_type="python",
                                    function_name=node.name,
                                )
                            )
                            curr_id += 1

            elif isinstance(node, ast.ClassDef):
                if node_end - node_start <= self.max_chunk_size:
                    c_text = source[node_start:node_end]
                    if c_text.strip():
                        chunks.append(
                            Chunk(
                                chunk_id=curr_id,
                                file_path=file_path,
                                first_character_index=node_start,
                                last_character_index=node_end,
                                content=c_text,
                                chunk_type="python",
                                class_name=node.name,
                            )
                        )
                        curr_id += 1
                else:
                    # Decompose large class into methods and header
                    class_pos = node_start
                    for child in node.body:
                        c_start, c_end = self._get_node_span(
                            child, line_offsets, source_len
                        )
                        if c_start > class_pos:
                            header_text = source[class_pos:c_start]
                            if header_text.strip():
                                for s_start, s_end in split_oversized(
                                    class_pos,
                                    c_start,
                                    self.max_chunk_size,
                                    overlap=100,
                                ):

                                    c_text = source[s_start:s_end]
                                    if c_text.strip():
                                        chunks.append(
                                            Chunk(
                                                chunk_id=curr_id,
                                                file_path=file_path,
                                                first_character_index=s_start,
                                                last_character_index=s_end,
                                                content=c_text,
                                                chunk_type="python",
                                                class_name=node.name,
                                            )
                                        )
                                        curr_id += 1

                        func_name: Optional[str] = None
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            func_name = child.name

                        if c_end - c_start <= self.max_chunk_size:

                            c_text = source[c_start:c_end]
                            if c_text.strip():
                                chunks.append(
                                    Chunk(
                                        chunk_id=curr_id,
                                        file_path=file_path,
                                        first_character_index=c_start,
                                        last_character_index=c_end,
                                        content=c_text,
                                        chunk_type="python",
                                        class_name=node.name,
                                        function_name=func_name,
                                    )
                                )
                                curr_id += 1
                        else:
                            for s_start, s_end in split_oversized(
                                c_start, c_end, self.max_chunk_size, overlap=200
                            ):
                                c_text = source[s_start:s_end]
                                if c_text.strip():
                                    chunks.append(
                                        Chunk(
                                            chunk_id=curr_id,
                                            file_path=file_path,
                                            first_character_index=s_start,
                                            last_character_index=s_end,
                                            content=c_text,
                                            chunk_type="python",
                                            class_name=node.name,
                                            function_name=func_name,
                                        )
                                    )
                                    curr_id += 1
                        class_pos = max(class_pos, c_end)

                    if class_pos < node_end:
                        tail_text = source[class_pos:node_end]
                        if tail_text.strip():
                            for s_start, s_end in split_oversized(
                                class_pos, node_end, self.max_chunk_size, overlap=100
                            ):
                                c_text = source[s_start:s_end]
                                if c_text.strip():
                                    chunks.append(
                                        Chunk(
                                            chunk_id=curr_id,
                                            file_path=file_path,
                                            first_character_index=s_start,
                                            last_character_index=s_end,
                                            content=c_text,
                                            chunk_type="python",
                                            class_name=node.name,
                                        )
                                    )
                                    curr_id += 1

            else:
                # Top-level statements (e.g. assignments, if __name__ == '__main__')
                if node_end - node_start <= self.max_chunk_size:
                    c_text = source[node_start:node_end]
                    if c_text.strip():
                        chunks.append(
                            Chunk(
                                chunk_id=curr_id,
                                file_path=file_path,
                                first_character_index=node_start,
                                last_character_index=node_end,
                                content=c_text,
                                chunk_type="python",
                            )
                        )
                        curr_id += 1
                else:
                    for s_start, s_end in split_oversized(
                        node_start, node_end, self.max_chunk_size, overlap=100
                    ):
                        c_text = source[s_start:s_end]
                        if c_text.strip():
                            chunks.append(
                                Chunk(
                                    chunk_id=curr_id,
                                    file_path=file_path,
                                    first_character_index=s_start,
                                    last_character_index=s_end,
                                    content=c_text,
                                    chunk_type="python",
                                )
                            )
                            curr_id += 1

            current_pos = max(current_pos, node_end)

        _flush_pending()

        # Remaining content at end of file
        if current_pos < source_len:
            trailing = source[current_pos:source_len]
            if trailing.strip():
                for s_start, s_end in split_oversized(
                    current_pos, source_len, self.max_chunk_size, overlap=100
                ):
                    c_text = source[s_start:s_end]
                    if c_text.strip():
                        chunks.append(
                            Chunk(
                                chunk_id=curr_id,
                                file_path=file_path,
                                first_character_index=s_start,
                                last_character_index=s_end,
                                content=c_text,
                                chunk_type="python",
                            )
                        )
                        curr_id += 1

        return chunks


class MarkdownChunker(BaseChunker):
    """Heading-based chunker for Markdown files."""

    RE_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")

    def _find_headings(self, source: str) -> List[Tuple[int, str]]:
        """Find line index and title of headings outside of code blocks.

        Args:
            source: Markdown source string.

        Returns:
            List of (char_start_offset, heading_title).
        """
        lines = source.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))

        in_code = False
        headings: List[Tuple[int, str]] = []

        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_code = not in_code
                continue

            if not in_code:
                match = self.RE_HEADING.match(stripped)
                if match:
                    title = match.group(2).strip()
                    headings.append((offsets[i], title))

        return headings

    def _split_section_by_paragraphs(
        self,
        source: str,
        sec_start: int,
        sec_end: int,
    ) -> List[Tuple[int, int]]:
        """Split a large section by paragraphs into slices <= max_chunk_size.

        Args:
            source: Full Markdown source.
            sec_start: Start offset of section.
            sec_end: End offset of section.

        Returns:
            List of (start, end) tuples <= max_chunk_size.
        """
        text = source[sec_start:sec_end]
        para_pattern = re.compile(r"\n\s*\n")
        matches = list(para_pattern.finditer(text))

        para_spans: List[Tuple[int, int]] = []
        p_start = 0
        for m in matches:
            p_end = m.start()
            if p_end > p_start:
                para_spans.append((sec_start + p_start, sec_start + p_end))
            p_start = m.end()
        if p_start < len(text):
            para_spans.append((sec_start + p_start, sec_start + len(text)))

        if not para_spans:
            return split_oversized(sec_start, sec_end, self.max_chunk_size, overlap=200)

        chunks_spans: List[Tuple[int, int]] = []
        curr_start: Optional[int] = None
        curr_end: Optional[int] = None

        for p_s, p_e in para_spans:
            p_len = p_e - p_s
            if p_len > self.max_chunk_size:
                if curr_start is not None and curr_end is not None:
                    chunks_spans.append((curr_start, curr_end))
                    curr_start = None
                    curr_end = None
                sub_slices = split_oversized(p_s, p_e, self.max_chunk_size, overlap=200)
                chunks_spans.extend(sub_slices)
                continue

            if curr_start is None:
                curr_start = p_s
                curr_end = p_e
            else:
                assert curr_end is not None
                combined_len = p_e - curr_start
                if combined_len <= self.max_chunk_size:
                    curr_end = p_e
                else:
                    chunks_spans.append((curr_start, curr_end))
                    curr_start = p_s
                    curr_end = p_e

        if curr_start is not None and curr_end is not None:
            chunks_spans.append((curr_start, curr_end))

        return chunks_spans

    def chunk_file(
        self,
        file_path: str,
        source: str,
        start_chunk_id: int = 0,
    ) -> List[Chunk]:
        """Chunk a Markdown file based on headings and paragraphs.

        Args:
            file_path: Relative path for grader.
            source: Markdown source string.
            start_chunk_id: Starting ID for chunks.

        Returns:
            List of Chunk objects.
        """
        if not source.strip():
            return []

        headings = self._find_headings(source)
        source_len = len(source)
        chunks: List[Chunk] = []
        curr_id = start_chunk_id

        sections: List[Tuple[int, int, Optional[str]]] = []
        if not headings:
            sections = [(0, source_len, None)]
        else:
            first_h_offset = headings[0][0]
            if first_h_offset > 0 and source[:first_h_offset].strip():
                sections.append((0, first_h_offset, None))

            for idx, (h_offset, title) in enumerate(headings):
                if idx + 1 < len(headings):
                    next_offset = headings[idx + 1][0]
                else:
                    next_offset = source_len

                sections.append((h_offset, next_offset, title))

        for sec_start, sec_end, sec_title in sections:
            sec_len = sec_end - sec_start
            if sec_len <= self.max_chunk_size:
                c_text = source[sec_start:sec_end]
                if c_text.strip():
                    chunks.append(
                        Chunk(
                            chunk_id=curr_id,
                            file_path=file_path,
                            first_character_index=sec_start,
                            last_character_index=sec_end,
                            content=c_text,
                            chunk_type="markdown",
                            heading=sec_title,
                        )
                    )
                    curr_id += 1
            else:
                spans = self._split_section_by_paragraphs(source, sec_start, sec_end)
                for s_start, s_end in spans:
                    c_text = source[s_start:s_end]
                    if c_text.strip():
                        chunks.append(
                            Chunk(
                                chunk_id=curr_id,
                                file_path=file_path,
                                first_character_index=s_start,
                                last_character_index=s_end,
                                content=c_text,
                                chunk_type="markdown",
                                heading=sec_title,
                            )
                        )
                        curr_id += 1

        return chunks


def chunk_corpus(

    corpus_root: str,
    max_chunk_size: int = 2000,
) -> List[Chunk]:
    """Ingest and chunk all Python and Markdown files in the corpus.

    Args:
        corpus_root: Path to repository root.
        max_chunk_size: Maximum character length for each chunk.

    Returns:
        List of all Chunk objects indexed with sequential IDs.
    """
    py_chunker = PythonChunker(max_chunk_size=max_chunk_size)
    md_chunker = MarkdownChunker(max_chunk_size=max_chunk_size)

    all_chunks: List[Chunk] = []
    chunk_id = 0

    for grader_path, abs_path in walk_corpus(corpus_root, {".py", ".md"}):
        content = read_file_safe(abs_path)
        if not content:
            continue

        if grader_path.endswith(".py"):
            file_chunks = py_chunker.chunk_file(
                grader_path, content, start_chunk_id=chunk_id
            )
        else:
            file_chunks = md_chunker.chunk_file(
                grader_path, content, start_chunk_id=chunk_id
            )

        for c in file_chunks:
            # Absolute hard constraint validation
            if len(c.content) > max_chunk_size:
                logger.error(
                    "Chunk %d exceeds max_chunk_size: %d > %d",
                    c.chunk_id,
                    len(c.content),
                    max_chunk_size,
                )
                raise ValueError(f"Chunk {c.chunk_id} exceeds max_chunk_size")
            all_chunks.append(c)
            chunk_id += 1

    return all_chunks
