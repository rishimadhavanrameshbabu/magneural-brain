import asyncio
from src.db.chroma_store import content_hash, is_duplicate
from src.utils.logger import get_logger

log = get_logger("dedup")

async def should_process(text: str, source_path: str) -> tuple:
    h = content_hash(text)
    loop = asyncio.get_running_loop()
    duplicate = await loop.run_in_executor(None, is_duplicate, h)

    if duplicate:
        log.info("Duplicate content skipped",
                 extra={"extra": {"hash": h, "source": source_path}})
        return False, h

    return True, h
