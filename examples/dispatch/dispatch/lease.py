"""Workers use leases to coordinate ownership of queued jobs."""

from dataclasses import dataclass


@dataclass
class Lease:
    owner: str
    expires_at: int

    def renew(self, worker: str, now: int, duration: int) -> bool:
        """Extend an unexpired lock when the caller owns the lease."""
        if worker != self.owner or now >= self.expires_at or duration <= 0:
            return False
        self.expires_at = now + duration
        return True

    def available(self, now: int) -> bool:
        """An expired lease can be claimed by another worker."""
        return now >= self.expires_at
