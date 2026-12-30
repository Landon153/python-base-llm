# Dispatch operations

## Quarantine

The dispatcher moves terminal delivery failures into quarantine after retry exhaustion.
Operators can inspect the dead-letter queue to see the job ID and final error reason.

## Replay a delivery

Confirm the external destination is healthy. Then put the original job back in the
queue with the same identifier so already-recorded receipt events remain idempotent.

## Runtime settings

Use DISPATCH_REGION to route requests to the closest dispatch workers.
Set DISPATCH_QUEUE_LIMIT to cap the number of jobs accepted by one worker.
