"""
SSE (Server-Sent Events) streaming manager.
Uses Redis pub/sub to bridge the Celery worker → FastAPI → Browser.
"""
from __future__ import annotations

import asyncio
import json
import logging

import redis.asyncio as aioredis

from app.config import settings
from app.context.schema import StreamEvent

logger = logging.getLogger(__name__)

CHANNEL_PREFIX = "mega:job:"


def job_channel(job_id: str) -> str:
    return f"{CHANNEL_PREFIX}{job_id}"


async def publish_event(event: StreamEvent) -> None:
    """Called by the Celery worker (sync context via asyncio.run)."""
    client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    try:
        channel = job_channel(event.job_id)
        payload = event.model_dump_json()
        await client.publish(channel, payload)
    finally:
        await client.aclose()


def publish_event_sync(event: StreamEvent) -> None:
    """Synchronous wrapper for use in Celery tasks — uses sync Redis client."""
    import redis as sync_redis
    try:
        client = sync_redis.from_url(settings.REDIS_URL, decode_responses=True)
        channel = job_channel(event.job_id)
        payload = event.model_dump_json()
        client.publish(channel, payload)
        client.close()
    except Exception as exc:
        logger.warning("Emit failed: %s", exc)


async def event_stream(job_id: str):
    """
    AsyncGenerator that subscribes to Redis pub/sub and yields SSE-formatted strings.
    Terminates when it receives an 'complete' or 'error' event.
    """
    client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    pubsub = client.pubsub()
    channel = job_channel(job_id)

    await pubsub.subscribe(channel)
    logger.info("SSE stream opened for job %s", job_id)

    try:
        # Heartbeat every 15s to keep connection alive
        timeout = 0
        while True:
            timeout += 1
            message = await asyncio.wait_for(
                pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0),
                timeout=2.0,
            )

            if message and message.get("type") == "message":
                data = message.get("data", "")
                yield f"data: {data}\n\n"

                try:
                    evt = json.loads(data)
                    if evt.get("event_type") in ("complete", "error"):
                        break
                except json.JSONDecodeError:
                    pass

            elif timeout % 15 == 0:
                # Heartbeat comment
                yield ": heartbeat\n\n"

            if timeout > 600:  # 10-minute hard timeout
                logger.warning("SSE stream for job %s timed out", job_id)
                break

    except asyncio.TimeoutError:
        pass
    except Exception as exc:
        logger.exception("SSE stream error for job %s: %s", job_id, exc)
        yield f"data: {json.dumps({'event_type': 'error', 'job_id': job_id, 'data': str(exc)})}\n\n"
    finally:
        await pubsub.unsubscribe(channel)
        await client.aclose()
        logger.info("SSE stream closed for job %s", job_id)
