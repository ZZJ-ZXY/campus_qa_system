from __future__ import annotations

from datetime import datetime
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader

from base.logger import logger


SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".pdf",
    ".docx",
}


def extract_document_text(
    file_path: str | Path,
) -> str:
    """根据文件类型提取TXT、Markdown、PDF或Word正文。"""
    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"文档不存在：{path}"
        )

    if not path.is_file():
        raise ValueError(
            f"文档路径不是文件：{path}"
        )

    suffix = path.suffix.lower()

    if suffix in {".txt", ".md"}:
        return _extract_text_file(path)

    if suffix == ".pdf":
        return _extract_pdf_file(path)

    if suffix == ".docx":
        return _extract_docx_file(path)

    raise ValueError(
        f"不支持的文档类型：{suffix}"
    )


def _extract_text_file(path: Path) -> str:
    """读取TXT或Markdown文本。"""
    try:
        content = path.read_text(
            encoding="utf-8-sig"
        ).strip()
    except (OSError, UnicodeDecodeError) as error:
        logger.exception("文本文件读取失败：%s", path)
        raise ValueError(
            f"文本文件读取失败：{path}"
        ) from error

    if not content:
        raise ValueError(f"文本文件内容为空：{path}")

    return content


def _extract_pdf_file(path: Path) -> str:
    """逐页提取PDF文本。"""
    try:
        reader = PdfReader(str(path))
    except Exception as error:
        logger.exception("PDF打开失败：%s", path)
        raise ValueError(
            f"PDF打开失败：{path}"
        ) from error

    page_texts: list[str] = []

    for page_index, page in enumerate(
        reader.pages,
        start=1,
    ):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            logger.exception(
                "PDF第%d页提取失败：%s",
                page_index,
                path,
            )
            continue

        page_text = page_text.strip()

        if page_text:
            page_texts.append(page_text)

    content = "\n\n".join(page_texts).strip()

    if not content:
        raise ValueError(
            f"PDF没有提取到文本，可能是扫描版：{path}"
        )

    logger.info(
        "PDF文本提取成功：%s，共%d页",
        path.name,
        len(reader.pages),
    )
    return content


def _extract_docx_file(path: Path) -> str:
    """提取Word段落和表格中的文本。"""
    try:
        word_document = DocxDocument(str(path))
    except Exception as error:
        logger.exception("Word打开失败：%s", path)
        raise ValueError(
            f"Word打开失败：{path}"
        ) from error

    text_parts: list[str] = []

    for paragraph in word_document.paragraphs:
        paragraph_text = paragraph.text.strip()
        if paragraph_text:
            text_parts.append(paragraph_text)

    for table in word_document.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
            ]
            row_text = " | ".join(
                cell for cell in cells if cell
            )
            if row_text:
                text_parts.append(row_text)

    content = "\n".join(text_parts).strip()

    if not content:
        raise ValueError(
            f"Word文档没有提取到文本：{path}"
        )

    logger.info(
        "Word文本提取成功：%s，共%d个文本块",
        path.name,
        len(text_parts),
    )
    return content


def load_documents_from_directory(
    directory_path: str | Path,
) -> list[Document]:
    """加载业务目录下的所有支持文档。"""
    root_path = Path(directory_path).resolve()

    if not root_path.exists() or not root_path.is_dir():
        raise NotADirectoryError(
            f"知识库目录不存在：{root_path}"
        )

    documents: list[Document] = []

    for source_dir in sorted(root_path.iterdir()):
        if not source_dir.is_dir():
            continue

        source = (
            source_dir.name
            .strip()
            .removesuffix("_data")
            .strip()
        )

        for file_path in sorted(
            source_dir.rglob("*")
        ):
            if not file_path.is_file():
                continue

            if (
                file_path.suffix.lower()
                not in SUPPORTED_EXTENSIONS
            ):
                logger.info(
                    "跳过暂不支持的文档类型：%s",
                    file_path,
                )
                continue

            try:
                content = extract_document_text(
                    file_path
                )
            except ValueError as error:
                logger.error(
                    "文档内容提取失败：%s | %s",
                    file_path,
                    error,
                )
                continue

            document = Document(
                page_content=content,
                metadata={
                    "source": source,
                    "file_name": file_path.name,
                    "file_path": str(file_path),
                    "timestamp": datetime.now().isoformat(),
                },
            )
            documents.append(document)

            logger.info(
                "文档加载成功：source=%s, file=%s",
                source,
                file_path.name,
            )

    logger.info(
        "文档加载完成，共%d个文档对象",
        len(documents),
    )
    return documents